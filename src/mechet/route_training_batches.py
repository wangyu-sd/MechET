"""Length-aware physical batches; preserve every MC record and its multiplicity."""


def training_batches(entries,max_batch_size,max_padded_tokens):
    if type(max_batch_size) is not int or max_batch_size<1:
        raise ValueError('INVALID_TRAINING_BATCH_SIZE')
    if type(max_padded_tokens) is not int or max_padded_tokens<1:
        raise ValueError('INVALID_TRAINING_PADDED_CAPACITY')
    indexed=list(enumerate(entries))
    indexed.sort(key=lambda pair:(-len(pair[1][0][0]),-len(pair[1][0][1]),pair[0]))
    batch=[];prefix=response=0
    for _,entry in indexed:
        key,_multiplicity=entry;p,r=key[:2]
        if len(p)+len(r)>max_padded_tokens:
            raise ValueError('TRAINING_SINGLE_RECORD_CAPACITY')
        new_prefix=max(prefix,len(p));new_response=max(response,len(r))
        if batch and (len(batch)>=max_batch_size
                      or (len(batch)+1)*(new_prefix+new_response)>max_padded_tokens):
            yield batch;batch=[];prefix=response=0
        batch.append(entry);prefix=max(prefix,len(p));response=max(response,len(r))
    if batch:yield batch
