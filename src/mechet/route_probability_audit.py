"""Preserve per-position numerical evidence without relaxing probability gates."""
import hashlib
import json
import math


def compare_receipt(receipt,reference,tolerance):
    ids=receipt['generated_token_ids'];native=receipt['behavior_logprobs']
    if not ids or len(ids)!=len(native) or len(ids)!=len(reference):
        raise ValueError('PROBABILITY_AUDIT_LENGTH')
    if (not math.isfinite(tolerance) or tolerance<=0
            or any(not math.isfinite(v) for v in [*native,*reference])):
        raise ValueError('PROBABILITY_AUDIT_FINITE')
    positions=[dict(position=i,token_id=token,native_logprob=a,reference_logprob=b,
        signed_difference=b-a,abs_difference=abs(b-a))
        for i,(token,a,b) in enumerate(zip(ids,native,reference))]
    worst=max(positions,key=lambda row:row['abs_difference'])
    return dict(request_id=receipt['request_id'],
        prompt_sha256=hashlib.sha256(json.dumps(receipt['prompt_token_ids']).encode()).hexdigest(),
        max_abs_difference=worst['abs_difference'],worst_position=worst['position'],
        within_tolerance=worst['abs_difference']<=tolerance,tolerance=tolerance,positions=positions)
