import torch
from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers


class CaptionTokenizer:
    def __init__(self, tok):
        self.tok = tok
        self.vocab_size = tok.get_vocab_size()
        self.pad_id = tok.token_to_id("<pad>")
        self.sos_id = tok.token_to_id("<sos>")
        self.eos_id = tok.token_to_id("<eos>")
        assert self.eos_id == self.vocab_size - 1

    def encode_batch(self, texts, ctx_len):
        out = torch.zeros(len(texts), ctx_len, dtype=torch.int32)
        for i, enc in enumerate(self.tok.encode_batch(list(texts))):
            ids = [self.sos_id] + enc.ids[: ctx_len - 2] + [self.eos_id]
            out[i, : len(ids)] = torch.tensor(ids, dtype=torch.int32)
        return out

    def encode(self, text):
        return self.tok.encode(text).ids


def build_tokenizer(cfg, captions):
    path = cfg.tok_dir / f"tokenizer_{cfg.preset}.json"
    if path.exists():
        return CaptionTokenizer(Tokenizer.from_file(str(path)))
    tok = Tokenizer(models.BPE(unk_token=None))
    tok.normalizer = normalizers.Lowercase()
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=cfg.vocab_target,
        special_tokens=["<pad>", "<sos>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    n = len(captions)
    train_caps = captions[: -cfg.n_val] if n > 2 * cfg.n_val else captions
    tok.train_from_iterator(train_caps, trainer)
    tok.add_special_tokens(["<eos>"])
    tok.save(str(path))
    return CaptionTokenizer(tok)


def encode_all(tokenizer, captions, ctx_len, chunk=20000):
    parts = [tokenizer.encode_batch(captions[i:i + chunk], ctx_len) for i in range(0, len(captions), chunk)]
    return torch.cat(parts)
