import json

def get_vocab_size(path):
    max_id = 0
    with open(path) as f:
        for line in f:
            ids = json.loads(line)["input_ids"]
            max_id = max(max_id, max(ids))
    return max_id + 1