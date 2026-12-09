"""Small generation controls around the frozen official BrickNet model recipe."""


class CompletePartCap:
    """Permit natural EOS, then force EOS at an odd path-line boundary."""
    def __init__(self, newline_id, maximum_newlines, eos_id, prompt_length):
        if maximum_newlines % 2 != 1:
            raise ValueError('A complete BrickNet path has 2*N-1 lines')
        self.newline_id = newline_id
        self.maximum_newlines = maximum_newlines
        self.eos_id = eos_id
        self.prompt_length = prompt_length

    def __call__(self, input_ids, scores):
        done = (input_ids[:, self.prompt_length:] == self.newline_id).sum(1) >= self.maximum_newlines
        scores[done] = float('-inf')
        scores[done, self.eos_id] = 0
        return scores
