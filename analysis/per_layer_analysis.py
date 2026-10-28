from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional
import numpy as np
import torch
import torch.nn as nn
import torch.fx as fx


# =====================================================================
# Constants & Operator Mappings
# =====================================================================

DTYPE_BYTES = {
    torch.float32:       4,
    torch.float:         4,
    torch.float16:       2,
    torch.half:          2,
    torch.bfloat16:      2,
    torch.float64:       8,
    torch.double:        8,
    torch.int8:          1,
    torch.qint8:         1,
    torch.uint8:         1,
    torch.quint8:        1,
    torch.int16:         2,
    torch.short:         2,
    torch.int32:         4,
    torch.int:           4,
    torch.qint32:        4,
    torch.int64:         8,
    torch.long:          8,
    torch.bool:          1,
    torch.quint4x2:      1,  # conservative: 1 byte
    torch.complex64:     8,
    torch.complex128:    16,
}

DTYPE_NAMES = {
    torch.float32:       "FLOAT32",
    torch.float16:       "FLOAT16",
    torch.bfloat16:      "BFLOAT16",
    torch.float64:       "FLOAT64",
    torch.int8:          "INT8",
    torch.qint8:         "INT8",
    torch.uint8:         "UINT8",
    torch.quint8:        "UINT8",
    torch.int16:         "INT16",
    torch.int32:         "INT32",
    torch.qint32:        "INT32",
    torch.int64:         "INT64",
    torch.bool:          "BOOL",
    torch.quint4x2:      "INT4",
    torch.complex64:     "COMPLEX64",
    torch.complex128:    "COMPLEX128",
}


# =====================================================================
# Data Structures (Identical interface to TFLite version)
# =====================================================================

@dataclass
class TensorInfo:
    """Metadata for a single tensor in the computational graph."""
    index: int
    name: str
    shape: tuple[int, ...]
    dtype: int                   # enum/hash value
    dtype_name: str              # e.g. "INT8", "FLOAT32", "TERNARY"
    element_bytes: float         # bytes per element (supports sub-byte/1-byte)
    total_bytes: int             # total storage in bytes
    is_weight: bool              # True = stored in Flash, False = SRAM activation


@dataclass
class OperatorInfo:
    """Metadata for a single operator in execution order."""
    index: int                   # position in the operator list
    op_type: str                 # human-readable name, e.g. "CONV_2D"
    op_code_int: int             # numeric identifier
    input_tensor_indices: list[int]  = field(default_factory=list)
    output_tensor_indices: list[int] = field(default_factory=list)
    groups: int = 1              # conv groups (for depthwise detection)


@dataclass
class ParsedModel:
    """Complete parsed representation of a PyTorch model graph."""
    tensor_table: dict[int, TensorInfo]     # keyed by tensor index
    operators: list[OperatorInfo]           # in execution order
    input_tensor_indices: list[int]         # graph-level inputs
    output_tensor_indices: list[int]        # graph-level outputs


# =====================================================================
# Helper Functions for Weight & Shape Inspection
# =====================================================================

def _is_ternary_tensor(t: torch.Tensor) -> bool:
    """
    Detect if a weight tensor represents ternary weights {-1, 0, +1} (or scaled ternary).
    Checks a sample first for speed, then verifies unique values.
    """
    if not isinstance(t, torch.Tensor) or t.numel() == 0 or t.is_quantized:
        return False
    with torch.no_grad():
        flat = t.detach().flatten()
        sample = flat[:min(4096, flat.numel())]
        uniq_sample = torch.unique(sample)
        if uniq_sample.numel() > 3 or uniq_sample.numel() <= 1:
            return False
        uniq = torch.unique(flat)
        if uniq.numel() <= 3:
            vals = set(torch.round(uniq * 1e5).div(1e5).tolist())
            if vals.issubset({-1.0, 0.0, 1.0}):
                return True
            # Also support symmetric scaled ternary {-alpha, 0, +alpha}
            if len(vals) == 3 and 0.0 in vals:
                non_zero = sorted([abs(x) for x in vals if x != 0.0])
                if abs(non_zero[0] - non_zero[1]) < 1e-4:
                    return True
    return False


def _get_tensor_dtype_and_bytes(t: torch.Tensor, is_weight: bool) -> tuple[str, int, int]:
    """
    Determine (dtype_name, element_bytes, total_bytes) for a PyTorch tensor.
    Handles FP32/FP16, INT8/quantized tensors, and Ternary weights.
    """
    numel = int(t.numel())
    if is_weight and _is_ternary_tensor(t):
        # Ternary weights: 2 bits/element theoretically (or 1 byte conservative unpacked).
        # Standard embedded analysis uses 1 byte unpacked or 2-bit packed (ceil(numel / 4)).
        # Here we report dtype as TERNARY and use 1 byte (matching INT4 conservative style in original code).
        elem_bytes = 1
        return "TERNARY", elem_bytes, numel * elem_bytes

    dtype_name = DTYPE_NAMES.get(t.dtype, str(t.dtype).replace("torch.", "").upper())
    elem_bytes = DTYPE_BYTES.get(t.dtype, t.element_size() if hasattr(t, "element_size") else 1)
    return dtype_name, elem_bytes, numel * elem_bytes


def _infer_dummy_input(model: nn.Module, device: torch.device) -> torch.Tensor:
    """
    Infer a valid input tensor shape purely from the model's first layer parameters
    so the user only needs to pass the `.pt` path.
    """
    if hasattr(model, "example_input_array") and model.example_input_array is not None:
        ex = model.example_input_array
        return ex[0] if isinstance(ex, (tuple, list)) else ex

    for m in model.modules():
        if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
            c_in = m.in_channels
            return torch.zeros((1, c_in, 32, 32), device=device)
        if isinstance(m, nn.Conv1d):
            c_in = m.in_channels
            return torch.zeros((1, c_in, 128), device=device)
        if isinstance(m, nn.Linear):
            c_in = m.in_features
            return torch.zeros((1, c_in), device=device)
        # Quantized equivalents
        if hasattr(m, "in_channels"):
            return torch.zeros((1, int(m.in_channels), 32, 32), device=device)
        if hasattr(m, "in_features"):
            return torch.zeros((1, int(m.in_features)), device=device)

    # Fallback inspection of first weight tensor in state_dict
    for _, param in model.state_dict().items():
        if isinstance(param, torch.Tensor) and param.ndim >= 2:
            if param.ndim == 4:
                return torch.zeros((1, param.shape[1], 32, 32), device=device)
            elif param.ndim == 2:
                return torch.zeros((1, param.shape[1]), device=device)

    return torch.zeros((1, 3, 32, 32), device=device)


def _normalize_module_op_type(mod: nn.Module) -> str:
    """Map a PyTorch nn.Module (standard, quantized, or custom ternary) to canonical op_type."""
    cls_name = type(mod).__name__.lower()

    if "convtranspose2d" in cls_name:
        return "TRANSPOSE_CONV"
    if "conv2d" in cls_name or "conv" in cls_name:
        groups = getattr(mod, "groups", 1)
        in_ch = getattr(mod, "in_channels", 0)
        if groups > 1 and groups == in_ch:
            return "DEPTHWISE_CONV_2D"
        return "CONV_2D"
    if "linear" in cls_name:
        return "FULLY_CONNECTED"
    if "maxpool" in cls_name:
        return "MAX_POOL_2D"
    if "avgpool" in cls_name or "adaptiveavgpool" in cls_name:
        return "AVERAGE_POOL_2D"
    if "relu6" in cls_name:
        return "RELU6"
    if "relu" in cls_name:
        return "RELU"
    if "hardswish" in cls_name:
        return "HARD_SWISH"
    if "sigmoid" in cls_name:
        return "LOGISTIC"
    if "tanh" in cls_name:
        return "TANH"
    if "batchnorm" in cls_name or "layernorm" in cls_name:
        return "MUL"
    if "flatten" in cls_name:
        return "RESHAPE"
    if "pad" in cls_name:
        return "PAD"
    if "identity" in cls_name:
        return "IDENTITY"
    return type(mod).__name__.upper()


def _normalize_func_op_type(target_name: str) -> str:
    """Map a TorchScript / FX / ATen function name to canonical op_type."""
    t = target_name.lower()
    if "conv_transpose2d" in t:
        return "TRANSPOSE_CONV"
    if "depthwise" in t:
        return "DEPTHWISE_CONV_2D"
    if "conv2d" in t or "_convolution" in t:
        return "CONV_2D"
    if "linear" in t or "addmm" in t or "matmul" in t:
        return "FULLY_CONNECTED"
    if "bmm" in t:
        return "BATCH_MATMUL"
    if "max_pool" in t:
        return "MAX_POOL_2D"
    if "avg_pool" in t or "adaptive_avg_pool" in t:
        return "AVERAGE_POOL_2D"
    if "mean" in t:
        return "MEAN"
    if "relu6" in t:
        return "RELU6"
    if "relu" in t:
        return "RELU"
    if "hardswish" in t:
        return "HARD_SWISH"
    if "sigmoid" in t:
        return "LOGISTIC"
    if "tanh" in t:
        return "TANH"
    if "add" in t:
        return "ADD"
    if "sub" in t:
        return "SUB"
    if "mul" in t:
        return "MUL"
    if "div" in t:
        return "DIV"
    if "max" in t:
        return "MAXIMUM"
    if "min" in t:
        return "MINIMUM"
    if "cat" in t or "concat" in t:
        return "CONCATENATION"
    if any(k in t for k in ("reshape", "view", "flatten", "squeeze", "unsqueeze", "contiguous")):
        return "RESHAPE"
    if "transpose" in t or "permute" in t:
        return "TRANSPOSE"
    if "pad" in t:
        return "PAD"
    return target_name.upper()


# =====================================================================
# Core Parsing Method (.pt -> ParsedModel)
# =====================================================================

def load_model(pt_path: str) -> ParsedModel:
    """
    Load a .pt file (ExportedProgram, TorchScript, nn.Module, or state_dict)
    supporting FP32, INT8, and Ternary weights, and build a ParsedModel.
    """
    path = Path(pt_path)
    if not path.exists():
        raise FileNotFoundError(f"Model file not found: {pt_path}")

    loaded = None
    # 1. Try torch.export.load first (PyTorch 2.x ExportedProgram)
    try:
        loaded = torch.export.load(str(path))
    except Exception:
        pass

    # 2. Try torch.jit.load (TorchScript archive)
    if loaded is None:
        try:
            loaded = torch.jit.load(str(path), map_location="cpu")
        except Exception:
            pass

    # 3. Try standard torch.load (nn.Module or state_dict checkpoint)
    if loaded is None:
        try:
            loaded = torch.load(str(path), map_location="cpu", weights_only=False)
        except TypeError:
            loaded = torch.load(str(path), map_location="cpu")

    # Dispatch to the appropriate graph extractor
    if hasattr(loaded, "graph_module") and hasattr(loaded, "graph_signature"):
        return _parse_exported_program(loaded)
    elif isinstance(loaded, torch.jit.ScriptModule):
        return _parse_script_module(loaded)
    elif isinstance(loaded, nn.Module):
        return _parse_nn_module(loaded)
    elif isinstance(loaded, dict):
        # Unwrap common checkpoint dict keys if a full model is inside
        for k in ("model", "net", "network", "module"):
            if k in loaded and isinstance(loaded[k], nn.Module):
                return _parse_nn_module(loaded[k])
        state_dict = loaded
        for k in ("model", "state_dict", "model_state_dict", "net", "weights"):
            if k in loaded and isinstance(loaded[k], dict):
                state_dict = loaded[k]
                break
        return _parse_state_dict_fallback(state_dict)
    else:
        raise TypeError(f"Unsupported .pt content type: {type(loaded)}")


def _parse_exported_program(ep) -> ParsedModel:
    """Parse a PyTorch 2.x ExportedProgram into a ParsedModel."""
    gm = ep.graph_module
    sig = ep.graph_signature
    state_dict = {**dict(ep.state_dict), **dict(ep.constants)}

    # Map placeholder node names to state_dict parameter/buffer names
    input_to_param = {}
    if hasattr(sig, "inputs_to_parameters"):
        input_to_param.update(sig.inputs_to_parameters)
    if hasattr(sig, "inputs_to_buffers"):
        input_to_param.update(sig.inputs_to_buffers)
    if hasattr(sig, "inputs_to_lifted_tensor_constants"):
        input_to_param.update(sig.inputs_to_lifted_tensor_constants)

    user_inputs = set(getattr(sig, "user_inputs", []))
    user_outputs = set(getattr(sig, "user_outputs", []))

    tensor_table: dict[int, TensorInfo] = {}
    node_to_tid: dict[str, int] = {}
    operators: list[OperatorInfo] = []
    sg_inputs: list[int] = []
    sg_outputs: list[int] = []

    def register_node_tensor(node: fx.Node, is_weight: bool = False, param_tensor: Optional[torch.Tensor] = None) -> int:
        if node.name in node_to_tid:
            return node_to_tid[node.name]
        t_idx = len(tensor_table)
        val = param_tensor if param_tensor is not None else node.meta.get("val", None)
        if isinstance(val, (tuple, list)) and len(val) > 0:
            val = val[0]

        if isinstance(val, torch.Tensor):
            shape = tuple(int(s) for s in val.shape)
            dtype_name, elem_bytes, total_bytes = _get_tensor_dtype_and_bytes(val, is_weight)
            dtype_code = hash(dtype_name) & 0xFFFF
        else:
            shape = ()
            dtype_name, elem_bytes, total_bytes, dtype_code = "FLOAT32", 4, 0, 0

        tensor_table[t_idx] = TensorInfo(
            index=t_idx,
            name=node.name,
            shape=shape,
            dtype=dtype_code,
            dtype_name=dtype_name,
            element_bytes=elem_bytes,
            total_bytes=total_bytes,
            is_weight=is_weight,
        )
        node_to_tid[node.name] = t_idx
        return t_idx

    for node in gm.graph.nodes:
        if node.op == "placeholder":
            if node.name in input_to_param:
                p_name = input_to_param[node.name]
                p_tensor = state_dict.get(p_name, None)
                register_node_tensor(node, is_weight=True, param_tensor=p_tensor)
            else:
                tid = register_node_tensor(node, is_weight=False)
                if not user_inputs or node.name in user_inputs:
                    sg_inputs.append(tid)

        elif node.op == "get_attr":
            attr_tensor = getattr(gm, node.target, None)
            register_node_tensor(node, is_weight=True, param_tensor=attr_tensor)

        elif node.op in ("call_function", "call_method"):
            in_nodes = [a for a in fx.node.map_arg(node.args, lambda n: n) if isinstance(n, fx.Node)]
            in_tids = [node_to_tid[n.name] for n in in_nodes if n.name in node_to_tid]
            out_tid = register_node_tensor(node, is_weight=False)

            target_str = str(node.target)
            op_type = _normalize_func_op_type(target_str)

            # Check if conv2d has groups == in_channels (Depthwise Conv2D)
            if op_type == "CONV_2D" and len(node.args) >= 7:
                groups = node.args[6] if isinstance(node.args[6], int) else 1
                if len(in_tids) >= 2:
                    w_shape = tensor_table[in_tids[1]].shape
                    if groups > 1 and len(w_shape) == 4 and w_shape[1] == 1:
                        op_type = "DEPTHWISE_CONV_2D"

            operators.append(OperatorInfo(
                index=len(operators),
                op_type=op_type,
                op_code_int=hash(op_type) & 0xFF,
                input_tensor_indices=in_tids,
                output_tensor_indices=[out_tid],
            ))

        elif node.op == "output":
            out_nodes = [a for a in fx.node.map_arg(node.args, lambda n: n) if isinstance(n, fx.Node)]
            for n in out_nodes:
                if n.name in node_to_tid:
                    sg_outputs.append(node_to_tid[n.name])

    return ParsedModel(
        tensor_table=tensor_table,
        operators=operators,
        input_tensor_indices=sg_inputs,
        output_tensor_indices=sg_outputs,
    )


def _parse_nn_module(model: nn.Module) -> ParsedModel:
    """
    Parse an eager or quantized nn.Module by running a forward pass with forward hooks
    to capture exact tensor lifetimes, shapes, weights (FP32/INT8/Ternary), and execution order.
    """
    model.eval()
    device = next(model.parameters(), torch.tensor(0.0)).device
    dummy_in = _infer_dummy_input(model, device)

    tensor_table: dict[int, TensorInfo] = {}
    operators: list[OperatorInfo] = []
    ptr_to_tid: dict[int, int] = {}

    def register_tensor(t: torch.Tensor, name: str, is_weight: bool) -> int:
        # Uniquely identify activation tensors by storage pointer + shape, or weights by id
        key = id(t) if is_weight else (t.data_ptr(), tuple(t.shape), t.stride())
        if key in ptr_to_tid:
            return ptr_to_tid[key]

        t_idx = len(tensor_table)
        shape = tuple(int(s) for s in t.shape)
        dtype_name, elem_bytes, total_bytes = _get_tensor_dtype_and_bytes(t, is_weight)

        # Convert PyTorch NCHW shapes to NHWC-like [N, H, W, C] or keep weights aligned with MAC logic
        tensor_table[t_idx] = TensorInfo(
            index=t_idx,
            name=name,
            shape=shape,
            dtype=hash(dtype_name) & 0xFFFF,
            dtype_name=dtype_name,
            element_bytes=elem_bytes,
            total_bytes=total_bytes,
            is_weight=is_weight,
        )
        ptr_to_tid[key] = t_idx
        return t_idx

    # Register input tensor
    in_tid = register_tensor(dummy_in, "input_0", is_weight=False)
    sg_inputs = [in_tid]

    hooks = []

    def make_hook(mod_name: str, mod: nn.Module):
        def hook(m, inputs, output):
            in_tids = []
            for idx, x in enumerate(inputs):
                if isinstance(x, torch.Tensor):
                    in_tids.append(register_tensor(x, f"{mod_name}_in_{idx}", is_weight=False))

            # Extract weights/biases (supports FP32, Ternary, and Quantized INT8 modules)
            w_tensor, b_tensor = None, None
            if hasattr(m, "weight") and callable(m.weight):
                # torch.ao.nn.quantized modules expose weight() as a method
                w_tensor = m.weight()
                b_tensor = m.bias() if hasattr(m, "bias") and callable(m.bias) else None
            else:
                w_tensor = getattr(m, "weight", None)
                b_tensor = getattr(m, "bias", None)

            if isinstance(w_tensor, torch.Tensor):
                w_tid = register_tensor(w_tensor, f"{mod_name}.weight", is_weight=True)
                in_tids.append(w_tid)
            if isinstance(b_tensor, torch.Tensor):
                b_tid = register_tensor(b_tensor, f"{mod_name}.bias", is_weight=True)
                in_tids.append(b_tid)

            out_tids = []
            outs = output if isinstance(output, (tuple, list)) else [output]
            for idx, y in enumerate(outs):
                if isinstance(y, torch.Tensor):
                    # If an in-place activation (e.g. ReLU(inplace=True)) reuses the pointer,
                    # create a distinct logical tensor entry for accurate layer-by-layer lifetime tracking.
                    if y.data_ptr() in [inputs[0].data_ptr()] if (inputs and isinstance(inputs[0], torch.Tensor)) else []:
                        y = y.clone()
                    out_tids.append(register_tensor(y, f"{mod_name}_out_{idx}", is_weight=False))

            op_type = _normalize_module_op_type(m)
            op_idx = len(operators)
            operators.append(OperatorInfo(
                index=op_idx,
                op_type=op_type,
                op_code_int=hash(op_type) & 0xFF,
                input_tensor_indices=in_tids,
                output_tensor_indices=out_tids,
                groups=getattr(m, "groups", 1),
            ))
        return hook

    for name, mod in model.named_modules():
        # Attach hooks only to leaf modules
        if len(list(mod.children())) == 0:
            hooks.append(mod.register_forward_hook(make_hook(name or "root", mod)))

    with torch.no_grad():
        final_out = model(dummy_in)

    for h in hooks:
        h.remove()

    sg_outputs = []
    if isinstance(final_out, torch.Tensor):
        if operators and operators[-1].output_tensor_indices:
            sg_outputs = list(operators[-1].output_tensor_indices)
        else:
            sg_outputs = [register_tensor(final_out, "output_0", is_weight=False)]
    elif isinstance(final_out, (tuple, list)):
        for idx, o in enumerate(final_out):
            if isinstance(o, torch.Tensor):
                sg_outputs.append(register_tensor(o, f"output_{idx}", is_weight=False))

    return ParsedModel(
        tensor_table=tensor_table,
        operators=operators,
        input_tensor_indices=sg_inputs,
        output_tensor_indices=sg_outputs,
    )


def _parse_script_module(script_mod: torch.jit.ScriptModule) -> ParsedModel:
    """Parse a TorchScript (.pt) module."""
    # If the ScriptModule has named children (submodules), hook-based tracing works cleanly;
    # otherwise fall back to state_dict + TorchScript graph inspection.
    children = list(script_mod.named_modules())
    if len(children) > 1:
        try:
            return _parse_nn_module(script_mod)
        except Exception:
            pass
    return _parse_state_dict_fallback(script_mod.state_dict())


def _parse_state_dict_fallback(state_dict: dict) -> ParsedModel:
    """
    Fallback parser when a .pt file contains ONLY a raw state_dict (weights) without class code.
    Reconstructs the sequential operator chain and propagates shapes automatically.
    """
    tensor_table: dict[int, TensorInfo] = {}
    operators: list[OperatorInfo] = []

    # Group parameters by layer prefix
    layer_params: dict[str, dict[str, torch.Tensor]] = defaultdict(dict)
    for k, v in state_dict.items():
        if isinstance(v, torch.Tensor):
            parts = k.rsplit(".", 1)
            prefix = parts[0] if len(parts) > 1 else k
            suffix = parts[1] if len(parts) > 1 else "weight"
            layer_params[prefix][suffix] = v

    # Determine initial input shape from first layer
    cur_shape = (1, 3, 32, 32)
    for prefix, params in layer_params.items():
        w = params.get("weight", None)
        if w is not None and w.ndim == 4:
            cur_shape = (1, int(w.shape[1]), 32, 32)
            break
        elif w is not None and w.ndim == 2:
            cur_shape = (1, int(w.shape[1]))
            break

    # Register graph input activation
    in_numel = int(np.prod(cur_shape))
    tensor_table[0] = TensorInfo(
        index=0,
        name="input_0",
        shape=cur_shape,
        dtype=1,
        dtype_name="FLOAT32",
        element_bytes=4,
        total_bytes=in_numel * 4,
        is_weight=False,
    )
    prev_act_tid = 0

    for prefix, params in layer_params.items():
        w = params.get("weight", None)
        if w is None:
            continue

        in_tids = [prev_act_tid]
        # Register weight tensor
        w_tid = len(tensor_table)
        w_shape = tuple(int(s) for s in w.shape)
        dtype_name, elem_bytes, total_bytes = _get_tensor_dtype_and_bytes(w, is_weight=True)
        tensor_table[w_tid] = TensorInfo(
            index=w_tid,
            name=f"{prefix}.weight",
            shape=w_shape,
            dtype=hash(dtype_name) & 0xFFFF,
            dtype_name=dtype_name,
            element_bytes=elem_bytes,
            total_bytes=total_bytes,
            is_weight=True,
        )
        in_tids.append(w_tid)

        # Register bias if present
        b = params.get("bias", None)
        if isinstance(b, torch.Tensor):
            b_tid = len(tensor_table)
            b_dtype, b_eb, b_tb = _get_tensor_dtype_and_bytes(b, is_weight=True)
            tensor_table[b_tid] = TensorInfo(
                index=b_tid,
                name=f"{prefix}.bias",
                shape=tuple(int(s) for s in b.shape),
                dtype=hash(b_dtype) & 0xFFFF,
                dtype_name=b_dtype,
                element_bytes=b_eb,
                total_bytes=b_tb,
                is_weight=True,
            )
            in_tids.append(b_tid)

        # Infer op type and output shape
        if len(w_shape) == 4:
            cout, cin_per_g, kh, kw = w_shape
            op_type = "DEPTHWISE_CONV_2D" if (cin_per_g == 1 and cout > 1) else "CONV_2D"
            if len(cur_shape) == 4:
                out_shape = (cur_shape[0], cout, cur_shape[2], cur_shape[3])
            else:
                out_shape = (1, cout, 32, 32)
        elif len(w_shape) == 2:
            cout, cin = w_shape
            op_type = "FULLY_CONNECTED"
            out_shape = (cur_shape[0] if len(cur_shape) > 0 else 1, cout)
        else:
            op_type = "MUL"
            out_shape = cur_shape

        out_tid = len(tensor_table)
        act_eb = 1 if dtype_name == "INT8" else 4
        act_dt = "INT8" if dtype_name == "INT8" else "FLOAT32"
        out_numel = int(np.prod(out_shape))
        tensor_table[out_tid] = TensorInfo(
            index=out_tid,
            name=f"{prefix}_out",
            shape=out_shape,
            dtype=hash(act_dt) & 0xFFFF,
            dtype_name=act_dt,
            element_bytes=act_eb,
            total_bytes=out_numel * act_eb,
            is_weight=False,
        )

        operators.append(OperatorInfo(
            index=len(operators),
            op_type=op_type,
            op_code_int=hash(op_type) & 0xFF,
            input_tensor_indices=in_tids,
            output_tensor_indices=[out_tid],
        ))
        prev_act_tid = out_tid
        cur_shape = out_shape

    return ParsedModel(
        tensor_table=tensor_table,
        operators=operators,
        input_tensor_indices=[0],
        output_tensor_indices=[prev_act_tid],
    )


# =====================================================================
# MAC, Element-Op, and Shape Analysis Helpers (PyTorch NCHW-aware)
# =====================================================================

def _numel(shape):
    n = 1
    for s in shape:
        n *= int(s)
    return n


def count_macs(pm: ParsedModel, op: OperatorInfo):
    """
    Shape-derived MAC count for PyTorch tensors.
    PyTorch Conv2d weights are [Cout, Cin/groups, kH, kW].
    PyTorch ConvTranspose2d weights are [Cin, Cout/groups, kH, kW].
    PyTorch Linear weights are [Cout, Cin].
    """
    ins, outs = op.input_tensor_indices, op.output_tensor_indices
    if not outs:
        return 0, ""
    out_shape = list(pm.tensor_table[outs[0]].shape)
    out_n = _numel(out_shape)
    t = op.op_type

    if t == "CONV_2D" and len(ins) >= 2:
        w = list(pm.tensor_table[ins[1]].shape)          # PyTorch: [Cout, Cin/g, kH, kW]
        if len(w) == 4:
            cout, cin_g, kh, kw = w[0], w[1], w[2], w[3]
            return out_n * kh * kw * cin_g, f"k{kh}x{kw} cin{cin_g}"

    if t == "DEPTHWISE_CONV_2D" and len(ins) >= 2:
        w = list(pm.tensor_table[ins[1]].shape)          # PyTorch: [C, 1, kH, kW]
        if len(w) == 4:
            kh, kw = w[2], w[3]
            return out_n * kh * kw, f"k{kh}x{kw} dw"

    if t == "TRANSPOSE_CONV" and len(ins) >= 2:
        w = list(pm.tensor_table[ins[1]].shape)          # PyTorch: [Cin, Cout/g, kH, kW]
        in_n = _numel(list(pm.tensor_table[ins[0]].shape))
        if len(w) == 4:
            cin, cout_g, kh, kw = w[0], w[1], w[2], w[3]
            return in_n * kh * kw * cout_g, f"k{kh}x{kw} tconv"

    if t == "FULLY_CONNECTED" and len(ins) >= 2:
        w = list(pm.tensor_table[ins[1]].shape)          # PyTorch: [Cout, Cin]
        if len(w) >= 2:
            return out_n * w[1], f"in{w[1]}"

    if t == "BATCH_MATMUL" and len(ins) >= 1:
        a = list(pm.tensor_table[ins[0]].shape)          # [..., M, K]
        if len(a) >= 2:
            return out_n * a[-1], f"K{a[-1]}"

    if t in ("ADD", "SUB", "MUL", "DIV", "MAXIMUM", "MINIMUM"):
        return 0, f"{out_n:,} elemwise"

    return 0, ""


def count_element_ops(pm: ParsedModel, op: OperatorInfo):
    """Non-MAC work: comparisons, adds, copies. Returns (ops, kind)."""
    ins, outs = op.input_tensor_indices, op.output_tensor_indices
    if not outs:
        return 0, ""
    out_n = _numel(list(pm.tensor_table[outs[0]].shape))
    in_n = _numel(list(pm.tensor_table[ins[0]].shape)) if ins else 0
    t = op.op_type

    if t in ("MAX_POOL_2D", "AVERAGE_POOL_2D"):
        return in_n, "cmp/add (approx, non-overlap)"
    if t == "MEAN":
        return in_n, "add (reduction)"
    if t in ("ADD", "SUB", "MUL", "DIV", "MAXIMUM", "MINIMUM"):
        return out_n, "elemwise"
    if t in ("PAD", "PADV2", "RESHAPE", "TRANSPOSE", "CONCATENATION"):
        return out_n, "copy"
    if t in ("RELU", "RELU6", "LOGISTIC", "TANH", "HARD_SWISH"):
        return out_n, "activation"
    return 0, ""


def _hw(pm: ParsedModel, indices: list[int], skip_weights: bool = True) -> str:
    """Spatial dims HxW of the first suitable 4D NCHW tensor in `indices`."""
    for idx in indices:
        t = pm.tensor_table[idx]
        if skip_weights and t.is_weight:
            continue
        if len(t.shape) == 4:
            # PyTorch NCHW -> H is shape[2], W is shape[3]
            return f"{t.shape[2]}x{t.shape[3]}"
        elif len(t.shape) == 3:
            return f"{t.shape[1]}x{t.shape[2]}"
    return "-"


def _channels(pm: ParsedModel, op: OperatorInfo):
    """(Cin, Cout) from the PyTorch weight tensor when present, else from NCHW activations."""
    ins, outs = op.input_tensor_indices, op.output_tensor_indices
    cin = cout = None

    if len(ins) >= 2 and pm.tensor_table[ins[1]].is_weight:
        w = pm.tensor_table[ins[1]].shape
        if op.op_type == "FULLY_CONNECTED" and len(w) >= 2:
            cin, cout = int(w[1]), int(w[0])
        elif op.op_type == "DEPTHWISE_CONV_2D" and len(w) == 4:
            cin = cout = int(w[0])
        elif op.op_type == "TRANSPOSE_CONV" and len(w) == 4:
            cin, cout = int(w[0]), int(w[1]) * op.groups
        elif len(w) == 4:                       # CONV_2D: [Cout, Cin/g, kH, kW]
            cin, cout = int(w[1]) * op.groups, int(w[0])

    if cin is None:
        for idx in ins:
            t = pm.tensor_table[idx]
            if not t.is_weight and len(t.shape) >= 2:
                # NCHW -> channel is shape[1]; 2D [N, C] -> channel is shape[1]
                cin = int(t.shape[1])
                break
    if cout is None and outs:
        o = pm.tensor_table[outs[0]].shape
        if len(o) >= 2:
            cout = int(o[1])
    return cin, cout


# =====================================================================
# Printing & Reporting Functions
# =====================================================================

def print_parsed_summary(pm: ParsedModel) -> None:
    """Print a human-readable summary of the parsed model."""
    n_weights = sum(1 for t in pm.tensor_table.values() if t.is_weight)
    n_activations = sum(1 for t in pm.tensor_table.values() if not t.is_weight)
    weight_bytes = sum(t.total_bytes for t in pm.tensor_table.values() if t.is_weight)

    print("=" * 65)
    print("PARSED MODEL SUMMARY")
    print("=" * 65)
    print(f"  Tensors:      {len(pm.tensor_table)}  "
          f"({n_weights} weights in Flash, {n_activations} activations in SRAM)")
    print(f"  Weight size:  {weight_bytes:,} bytes ({weight_bytes / 1024:.1f} KB)")
    print(f"  Operators:    {len(pm.operators)}")
    print(f"  Graph inputs:  {pm.input_tensor_indices}")
    print(f"  Graph outputs: {pm.output_tensor_indices}")
    print()

    print("OPERATOR LIST (execution order):")
    print("-" * 65)
    print(f"  {'#':<4} {'Op Type':<25} {'Inputs':<20} {'Outputs':<15} {'Input Shape':<20} {'Output shape':<15}")
    print("-" * 65)
    for op in pm.operators:
        in_hw = _hw(pm, op.input_tensor_indices, skip_weights=True)
        out_hw = _hw(pm, op.output_tensor_indices, skip_weights=False)
        print(f"  {op.index:<4} {op.op_type:<25} {str(op.input_tensor_indices):<20} "
              f"{str(op.output_tensor_indices):<15} {in_hw:<20} {out_hw:<15}")


def report(pm: ParsedModel, RAM_per_layer_list: dict[int, int], total_flash: int, dtype_hist: dict):
    """Print the consolidated analysis. Returns (peak_op_index, total_macs)."""
    macs, eops, notes = {}, {}, {}
    for op in pm.operators:
        m, mn = count_macs(pm, op)
        e, en = count_element_ops(pm, op)
        macs[op.index], eops[op.index] = m, e
        notes[op.index] = mn or en

    total_macs, total_eops = sum(macs.values()), sum(eops.values())
    peak_op = max(RAM_per_layer_list, key=RAM_per_layer_list.get) if RAM_per_layer_list else 0
    peak_ram = RAM_per_layer_list.get(peak_op, 0)
    peak_op_type = pm.operators[peak_op].op_type if pm.operators else "NONE"

    # ---- 1. model summary ----
    n_w = sum(1 for t in pm.tensor_table.values() if t.is_weight)
    print("=" * 104)
    print("MODEL SUMMARY")
    print("=" * 104)
    print(f"  Tensors {len(pm.tensor_table)} ({n_w} weights / "
          f"{len(pm.tensor_table) - n_w} activations)   Operators {len(pm.operators)}")
    print(f"  Flash (weights) {total_flash:,} B ({total_flash / 1024:.1f} KB)   "
          f"Peak SRAM {peak_ram:,} B "
          f"({peak_ram / 1024:.1f} KB) @ layer {peak_op} "
          f"{peak_op_type}")
    print(f"  Total {total_macs / 1e6:.2f} MMAC   {total_eops / 1e6:.2f} M elemops   "
          f"dtypes {dict(dtype_hist)}")
    print(f"  I/O  in={pm.input_tensor_indices}  out={pm.output_tensor_indices}")

    # ---- 2. per-layer ----
    print("\n" + "=" * 104)
    print("PER-LAYER")
    print("=" * 104)
    print(f"  {'#':<4} {'Op Type':<22} {'HxW in>out':<16} {'Cin>Cout':<12} "
          f"{'SRAM':>10} {'MACs':>14} {'%':>6} {'ElemOps':>12}  Note")
    print("-" * 104)
    for op in pm.operators:
        cin, cout = _channels(pm, op)
        ch = f"{cin if cin is not None else '-'}>{cout if cout is not None else '-'}"
        hw = f"{_hw(pm, op.input_tensor_indices)}>{_hw(pm, op.output_tensor_indices, False)}"
        m, ram = macs[op.index], RAM_per_layer_list[op.index]
        pct = 100.0 * m / total_macs if total_macs else 0.0
        star = "*" if op.index == peak_op else " "
        print(f" {star}{op.index:<4} {op.op_type:<22} {hw:<16} {ch:<12} "
              f"{ram:>10,} {m:>14,} {pct:>5.1f}% {eops[op.index]:>12,}  "
              f"{notes[op.index]}")

    # ---- 3. op-type rollup ----
    agg = defaultdict(lambda: {"n": 0, "macs": 0, "eops": 0, "peak": 0, "sum": 0})
    for op in pm.operators:
        a = agg[op.op_type]
        a["n"] += 1
        a["macs"] += macs[op.index]
        a["eops"] += eops[op.index]
        a["sum"] += RAM_per_layer_list[op.index]
        a["peak"] = max(a["peak"], RAM_per_layer_list[op.index])

    print("\n" + "=" * 104)
    print("BY OP TYPE")
    print("=" * 104)
    print(f"  {'Op Type':<24} {'N':>4} {'MACs':>15} {'%':>6} {'ElemOps':>13} "
          f"{'Peak SRAM':>12} {'Avg SRAM':>12}")
    print("-" * 104)
    for k in sorted(agg, key=lambda k: agg[k]["macs"], reverse=True):
        a = agg[k]
        pct = 100.0 * a["macs"] / total_macs if total_macs else 0.0
        print(f"  {k:<24} {a['n']:>4} {a['macs']:>15,} {pct:>5.1f}% "
              f"{a['eops']:>13,} {a['peak']:>12,} {a['sum'] // a['n']:>12,}")

    if total_macs:
        hot = max(macs, key=macs.get)
        print(f"\n  HOTTEST LAYER: {hot} ({pm.operators[hot].op_type}) "
              f"{macs[hot]:,} MACs ({100.0 * macs[hot] / total_macs:.1f}%)")

    return peak_op, total_macs


# =====================================================================
# Main Entry Point: analyze(PATH)
# =====================================================================

def analyze(PATH: str):
    """
    Main entry point. Takes a .pt file path (FP32, INT8, or Ternary weights model),
    performs tensor lifetime & layer-by-layer SRAM/Flash/MAC analysis, prints the
    report, and returns (peak_sram_bytes, total_macs).
    """
    # 1. Parse the PyTorch model from PATH
    pm = load_model(PATH)

    # 2. Compute tensor birth and death operator indices
    birth = {}
    death = {}

    for t_idx in pm.input_tensor_indices:
        birth[t_idx] = -1

    for t_idx in pm.output_tensor_indices:
        death[t_idx] = len(pm.operators) - 1

    for op in pm.operators:
        for t_idx in op.output_tensor_indices:
            if t_idx not in birth:
                birth[t_idx] = op.index
        for t_idx in op.input_tensor_indices:
            if not pm.tensor_table[t_idx].is_weight:
                death[t_idx] = max(death.get(t_idx, op.index), op.index)

    # 3. Categorize tensors into Flash (weights) vs SRAM (activations)
    activation_sizes = {}
    total_flash = 0
    dtype_hist = defaultdict(int)

    for t_idx, t_info in pm.tensor_table.items():
        dtype_hist[t_info.dtype_name] += 1
        if not t_info.is_weight:
            activation_sizes[t_idx] = t_info.total_bytes
        else:
            total_flash += t_info.total_bytes

    # 4. Calculate layer-by-layer SRAM usage from live activations
    RAM_per_layer_list = {}
    for op in pm.operators:
        RAM_per_layer = 0
        for t_idx, size_bytes in activation_sizes.items():
            if birth.get(t_idx, 0) <= op.index <= death.get(t_idx, len(pm.operators) - 1):
                RAM_per_layer += size_bytes
        RAM_per_layer_list[op.index] = RAM_per_layer

    # 5. Print Tensor Lifetimes
    print("\n" + "=" * 65)
    print("TENSOR LIFETIMES")
    print("=" * 65)
    for t_idx in sorted(birth.keys()):
        b = birth.get(t_idx, "N/A")
        d = death.get(t_idx, "N/A")
        name = pm.tensor_table[t_idx].name if t_idx in pm.tensor_table else "unknown"
        print(f"  Tensor {t_idx:<4} birth={str(b):<5} death={str(d):<5} {name}")
    print()

    # 6. Generate full report and return (peak_sram, total_macs)
    peak_op, total_macs = report(pm, RAM_per_layer_list, total_flash, dtype_hist)
    peak_sram = RAM_per_layer_list.get(peak_op, 0)
    return peak_sram, total_macs
