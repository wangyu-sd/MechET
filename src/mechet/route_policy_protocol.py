"""Explicit model-family dispatch; legacy Qwen3.5 callers keep their prefix."""


def route_tool_prefix(tokenizer, messages, tools, cfg):
    protocol = cfg.get('policy_protocol', 'qwen35_tool_span_v1')
    family = cfg.get('policy_model_family')
    if protocol == 'qwen3_tool_span_v1':
        if family != 'qwen3':
            raise ValueError('MODEL_PROTOCOL_FAMILY_MISMATCH')
        from .qwen3_protocol import tool_prefix
    elif protocol == 'qwen35_tool_span_v1':
        if family not in (None, 'qwen3_5_text'):
            raise ValueError('MODEL_PROTOCOL_FAMILY_MISMATCH')
        from .qwen35_protocol import tool_prefix
    else:
        raise ValueError('UNKNOWN_POLICY_PROTOCOL:'+str(protocol))
    return tool_prefix(tokenizer, messages, tools)
