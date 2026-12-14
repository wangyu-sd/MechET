"""Observe the first malformed categorical input without changing the policy."""


class InvalidPolicyDistribution(FloatingPointError):
    def __init__(self,rows,diagnostics):
        super().__init__('INVALID_POLICY_DISTRIBUTION:rows='+str(rows))
        self.diagnostics=diagnostics


def describe_distribution_failure(scores,input_ids,*,bad_rows,request_ids,
                                  finished,decode_step,prompt_width):
    import torch
    # This runs only AFTER a malformed distribution was detected. CPU reductions
    # avoid allocating vocabulary-sized diagnostic masks in an exhausted GPU.
    logits=scores.detach().cpu()
    ids=input_ids.detach().cpu()
    known=finished is not None
    done=(finished.detach().cpu().bool().tolist() if known else
          [None]*len(request_ids))
    rows=[]
    for index in bad_rows:
        row=logits[index];finite=row[torch.isfinite(row)]
        rows.append(dict(index=index,request_id=request_ids[index],finished=done[index],
            nan_logits=int(torch.isnan(row).sum()),
            positive_inf_logits=int(torch.isposinf(row).sum()),
            negative_inf_logits=int(torch.isneginf(row).sum()),
            finite_min=float(finite.min()) if finite.numel() else None,
            finite_max=float(finite.max()) if finite.numel() else None,
            generated_token_ids=ids[index,prompt_width:].tolist()))
    return dict(decode_step=decode_step,prompt_width=prompt_width,
        input_width=ids.shape[1],batch_size=len(request_ids),finished_state_known=known,
        finished_mask=done,invalid_rows=bad_rows,
        invalid_finished_rows=[i for i in bad_rows if done[i] is True],
        invalid_active_rows=[i for i in bad_rows if done[i] is False],
        logits_dtype=str(scores.dtype),device=str(scores.device),rows=rows)
