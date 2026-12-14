"""Real-H20 tensor/kernel unit checks; no model weights or reaction data."""
import argparse
import importlib
import hashlib
import json
import os
from pathlib import Path
import time


def verify(output=None,contract=None):
    root=Path(__file__).resolve().parents[1]
    from mechet.route_runtime_efficiency import PROFILE,kernel_config_bindings,configure_profile,unit_receipt_path
    cfg=(json.loads(Path(contract).read_text()) if contract else
         dict(fla_kernel_profile=PROFILE,runtime_config_files_sha256=kernel_config_bindings(root)))
    if contract:
        expected=unit_receipt_path(cfg).resolve()
        if output is not None and Path(output).resolve()!=expected:
            raise ValueError('KERNEL_UNIT_OUTPUT_BINDING_MISMATCH')
        output=expected
    if output is None:
        raise ValueError('KERNEL_UNIT_OUTPUT_REQUIRED')
    environment=configure_profile(cfg,root)
    cache=Path(os.environ['TRITON_CACHE_DIR']).resolve()
    output=Path(output).resolve()
    shared=Path('/aaa/fionafyang/buddy1')
    if not cache.is_relative_to(shared) or not output.is_relative_to(shared):
        raise ValueError('SHARED_STORAGE_REQUIRED')
    print(json.dumps(dict(event='kernel-unit-runtime-import-start',profile=PROFILE)),flush=True)
    if cfg.get('transformers_import_index'):
        from mechet.route_transformers_import import import_transformers_indexed
        import_transformers_indexed(cfg)
    import torch
    import triton
    from mechet.qwen35_protocol import validate_runtime_versions
    validate_runtime_versions(torch_version=torch.__version__,cuda_version=torch.version.cuda,
                              triton_version=triton.__version__)
    if not torch.cuda.is_available() or 'H20' not in torch.cuda.get_device_name(0):
        raise ValueError('REAL_H20_KERNEL_UNIT_REQUIRED')
    torch.cuda.set_device(0);torch.set_num_threads(1);torch.manual_seed(37)
    print(json.dumps(dict(event='kernel-unit-start',gpu=torch.cuda.get_device_name(0),
        profile=PROFILE,environment=environment)),flush=True)
    module=importlib.import_module('fla.modules.l2norm')
    cache_module=importlib.import_module('fla.ops.utils.cache')
    assert cache_module.FLA_CACHE_MODE.value=='default'
    def unexpected_search(*args,**kwargs):
        raise AssertionError('UNEXPECTED_L2NORM_AUTOTUNE_SEARCH')
    kernels=[module.l2norm_fwd_kernel,module.l2norm_bwd_kernel]
    # Only this isolated numerical-test process is instrumented. Shared runtime
    # files and the running training processes are never modified.
    for kernel in kernels:kernel._bench=unexpected_search
    cases=[(17,64,torch.float32,None),(257,128,torch.float32,None),
           (65537,128,torch.float32,None),(17,64,torch.bfloat16,None),
           (257,128,torch.bfloat16,None),(33,256,torch.bfloat16,None),
           (257,128,torch.bfloat16,torch.float32),(65537,128,torch.bfloat16,torch.float32)]
    results=[]
    for rows,width,dtype,output_dtype in cases:
        began=time.monotonic()
        x=torch.randn(rows,width,device='cuda',dtype=dtype,requires_grad=True)
        ref=x.detach().clone().requires_grad_(True)
        actual=module.l2norm(x,eps=1e-6,output_dtype=output_dtype)
        expected=(ref.float()*torch.rsqrt(ref.float().square().sum(-1,keepdim=True)+1e-6)).to(
            output_dtype or dtype)
        grad=torch.randn_like(actual)
        actual_grad=torch.autograd.grad(actual,x,grad)[0]
        expected_grad=torch.autograd.grad(expected,ref,grad)[0]
        if dtype==torch.float32:
            forward_tolerance=dict(rtol=1e-5,atol=1e-6)
            gradient_tolerance=dict(rtol=2e-5,atol=3e-6)
        else:
            forward_tolerance=dict(rtol=.008,atol=2e-4)
            gradient_tolerance=dict(rtol=.02,atol=.002)
        torch.testing.assert_close(actual,expected,**forward_tolerance)
        torch.testing.assert_close(actual_grad,expected_grad,**gradient_tolerance)
        torch.cuda.synchronize()
        row=dict(rows=rows,width=width,dtype=str(dtype),output_dtype=str(output_dtype or dtype),
            max_abs_forward_error=float((actual.float()-expected.float()).abs().max()),
            max_abs_gradient_error=float((actual_grad.float()-expected_grad.float()).abs().max()),
            forward_tolerance=forward_tolerance,gradient_tolerance=gradient_tolerance,
            elapsed_seconds=time.monotonic()-began)
        results.append(row);print(json.dumps(dict(event='kernel-unit-case-pass',**row)),flush=True)
        del x,ref,actual,expected,grad,actual_grad,expected_grad
    for kernel in kernels:
        assert kernel.cache
        assert all(c.kwargs=={'BT':64} and c.num_warps==4 and c.num_stages==2
                   for c in kernel.cache.values())
    from mechet.route_training_contract import atomic_json
    report=dict(status='PASS',scope='numerical GPU kernel unit; no model or chemistry evaluation',
        profile=PROFILE,gpu=torch.cuda.get_device_name(0),runtime_configs=cfg['runtime_config_files_sha256'],
        autotune_search_forbidden=True,cases=results,
        source_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        contract_sha256=hashlib.sha256(Path(contract).read_bytes()).hexdigest() if contract else None,
        kernel_sources_sha256={str(Path(m.__file__).resolve()):hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest()
                               for m in (module,cache_module)})
    atomic_json(output,report)
    print(json.dumps(dict(event='kernel-unit-pass',cases=len(results),output=str(output))),flush=True)
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--contract',type=Path)
    args=parser.parse_args();verify(args.output,args.contract)
