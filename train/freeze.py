from typing import List, Tuple, Optional
import torch
import copy
import torch.fx as fx
import torch.nn as nn
from train.ternary import TERNARY_TYPES, _set_submodule

# check if the layer is ternary, else fall back to dafault
class TernaryLeafTracer(fx.Tracer):
    def is_leaf_module(self, m : nn.Module, qualname: str) ->bool:
        if isinstance(m, TERNARY_TYPES):
            return True
        # by default, torch.nn modules stay leaves
        return super().is_leaf_module(m, qualname)
        

def find_pairs(model: nn.Module) -> Tuple[List[Tuple[str, str]], List[str]]:
    """Return (pairs, unpaired).
    pairs:    [(conv_name, bn_name)] where conv is ternary and its ONLY user is a BatchNorm2d
    unpaired: names of ternary layers that are not in a pair (SE convs, classifier, ...)
    """
    graph = TernaryLeafTracer().trace(model)
    pairs, unpaired = [], []
    for node in graph.nodes:
        #skip if if is not call_module
        if node.op != "call_module":
            continue
        #skip if not ternary module
        if not isinstance(model.get_submodule(node.target), TERNARY_TYPES):
            continue

        # user = the next node of the current, and node.users should only be the BN = 1
        user = next(iter(node.users)) if len(node.users) == 1 else None
        # user op should be call module as well 
        if (user is not None and user.op == "call_module"
                #must be batchnorm 
                and isinstance(model.get_submodule(user.target), nn.BatchNorm2d)):
            #append to the list
            pairs.append((node.target, user.target))
        else:
            unpaired.append(node.target)
    return pairs, unpaired

@torch.no_grad()
def compute_fold(layer, bn: Optional[nn.BatchNorm2d]):
    W = layer.weight
    F = W.shape[0]

    _, alpha, delta = layer.ternary_weight()

    # make sure T is one of {-1, 0, +1}
    T = W.sign() * (W.abs() > delta).to(W.dtype)                  

    # per-channel [F,1,..] or per-layer scalar -> [F]
    alpha = alpha.double().flatten().expand(F)

    #the conv bias                    
    c = layer.bias.double() if layer.bias is not None else torch.zeros(F, dtype=torch.float64, device=W.device)

    # if bn is not availble, use the alpha and conv bias as s and b 
    if bn is None:
        s, b = alpha, c

    # if batchnorm
    else:
        gamma, beta = bn.weight.double(), bn.bias.double()
        mean, var = bn.running_mean.double(), bn.running_var.double()
        sigma_hat = torch.sqrt(var + bn.eps)

        # the affine map 
        s = gamma * alpha / sigma_hat
        b = beta + gamma * (c - mean) / sigma_hat

    #return the Ternary weights, s and b 
    return T, s.float(), b.float()


def make_plain_conv(layer: nn.Conv2d, T: torch.Tensor) -> nn.Conv2d:
    """Plain Conv2d with the same configuration as `layer`, weight = T, no bias."""
    # TODO 1: construct nn.Conv2d with identical hyperparams, bias=False, same device/dtype
    # TODO 2: copy T into its weight (in place, no grad)
    ...


@torch.no_grad()
def emit_pair(model: nn.Module, conv_name: str, bn_name: str) -> None:
    conv = model.get_submodule(conv_name)
    bn = model.get_submodule(bn_name)

    # TODO 3: T, s, b = compute_fold(...)        <- before any mutation
    # TODO 4: swap conv for make_plain_conv(conv, T) via _set_submodule
    # TODO 5: rewrite BN in place:
    #           weight <- s, bias <- b, running_mean <- 0, running_var <- 1 - eps