
class LabelEncoder:
    def __init__(self, vocab):
        self.char_to_idx = {ch: i for i, ch in enumerate(vocab)}
        self.idx_to_char = {i: ch for i, ch in enumerate(vocab)}
        self.blank_idx = 0  # following CTC convention

    def encode(self, text):
        return [self.char_to_idx.get(c, self.blank_idx) for c in text]

    def decode(self, indices):
        return ''.join([self.idx_to_char.get(i, '') for i in indices])