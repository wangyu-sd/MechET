"""Qwen3 SFT-owned tool prefix, shared by continuation and inference."""
from .assistant_masking import render_chat, render_qwen_sft_tool_prefix, tokenize_text

OFFICIAL_MODEL = 'Qwen/Qwen3-8B'
OFFICIAL_REVISION = 'b968826d9c46dd6066d109eabc6255188de91218'
PROTOCOL = 'qwen3_tool_span_v1'


def tool_prefix(tokenizer, messages, tools):
    if not tools or not messages or messages[-1].get('role') != 'user':
        raise ValueError('QWEN3_EXPECTS_CURRENT_USER_STATE_AND_TOOLS')
    return render_qwen_sft_tool_prefix(tokenizer, list(messages), tools=list(tools))


def encode_tool_decision(tokenizer, row, *, max_length):
    messages = list(row['messages'])
    indices = [i for i, m in enumerate(messages) if m.get('role') == 'assistant']
    if len(indices) != 1:
        raise ValueError('EXPECTED_ONE_ASSISTANT_TOOL_DECISION')
    index = indices[0]
    assistant = messages[index]
    if assistant.get('content') or len(assistant.get('tool_calls', [])) != 1:
        raise ValueError('EXPECTED_ONE_EMPTY_CONTENT_TOOL_CALL')
    prefix = tool_prefix(tokenizer, messages[:index], row['tools'])
    # Qwen3 inserts an empty <think> block when assistant is the FINAL turn,
    # but the old tool SFT serialized a paired assistant/tool exchange. Retain
    # that structural boundary with an EMPTY result, never the future answer.
    call = assistant['tool_calls'][0].get('function', assistant['tool_calls'][0])
    paired = messages[:index+1] + [dict(role='tool', name=call['name'], content='')]
    full = render_chat(tokenizer, paired, tools=row['tools'])
    if not full.startswith(prefix) or not full[len(prefix):].startswith('<tool_call>'):
        raise ValueError('QWEN3_TEMPLATE_PREFIX_PARITY_FAILED')
    ids, prompt_ids = tokenize_text(tokenizer, full), tokenize_text(tokenizer, prefix)
    if ids[:len(prompt_ids)] != prompt_ids:
        raise ValueError('QWEN3_TOKEN_PREFIX_PARITY_FAILED')
    eos = tokenize_text(tokenizer, '<|im_end|>')
    if len(eos) != 1:
        raise ValueError('QWEN3_EOS_NOT_SINGLE_TOKEN')
    start = len(prompt_ids)
    try:
        end = ids.index(eos[0], start)+1
    except ValueError as exc:
        raise ValueError('QWEN3_TOOL_EOS_MISSING') from exc
    # Do not include future tool results or truncate the executor-owned state.
    ids = ids[:end]
    labels = [-100]*start + ids[start:end]
    return dict(input_ids=ids, attention_mask=[1]*len(ids), labels=labels), dict(
        raw_length=len(ids), exceeds_max_length=len(ids)>max_length,
        assistant_turns=1, assistant_spans=[[start, end]], supervised_tokens=end-start,
        mask_method='qwen3_owned_tool_span_v1', prefix_token_parity=True,
        future_tool_response_tokens=0)
