"""Import the audit extension without loading the chemistry package in vLLM."""
import importlib.util
from pathlib import Path

_path=Path(__file__).resolve().parents[1]/'src/mechet/route_vllm_adapter.py'
_spec=importlib.util.spec_from_file_location('route_vllm_adapter_isolated',_path)
_module=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(_module)


class RouteVllmAuditWorker:
    def verify_route_lora(self,adapter_id,path):
        return _module.RouteVllmAuditWorker.verify_route_lora(self,adapter_id,path)
