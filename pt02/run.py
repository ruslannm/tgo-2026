"""Работа 2 заочного отделения. Задание: part-time/assignments/02/README.md в репозитории курса.

Декодер-трансформер с нуля на torch: свой BPE из работы 1, обучение по следующему токену,
генерация с температурой и top-p, сравнение со счетчиками (биграммы).

Запуск: python pt02/run.py, для CI python pt02/run.py --fast.
Артефакты пишутся в pt02/artifacts/.
"""
import argparse
import functools
import importlib.util
import json
import math
import random
import time
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ARTIFACTS = HERE / "artifacts"
CORPUS = HERE / "corpus.txt"
DEFAULT_BPE = HERE.parent / "pt01" / "artifacts" / "bpe.json"
CORPUS_URL = "https://raw.githubusercontent.com/nevmenandr/word2vec-russian-novels/master/books_before/WarAndPeace.txt"

SEED = 42
PROMPT = "князь андрей"

# Конфигурация модели из задания.
D_MODEL = 128
N_LAYERS = 4
N_HEADS = 4
D_FF = 512
CONTEXT = 128
LR = 1e-3
WARMUP = 20
ALPHA_BIGRAM = 0.01


def load_pt01():
    """Подключаем pt01/run.py ради переиспользования функций первой работы."""
    path = HERE.parent / "pt01" / "run.py"
    spec = importlib.util.spec_from_file_location("pt01_run", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"не удалось загрузить {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


PT01 = load_pt01()

# Модель и токенизатор текущего прогона: нужны функции generate() по контракту задания.
MODEL: "TinyGPT | None" = None
TOKENIZER: "Tokenizer | None" = None


# ---------------------------------------------------------------- данные

def load_corpus() -> str:
    if CORPUS.exists():
        return CORPUS.read_text(encoding="utf-8")
    # Первая работа уже могла скачать корпус рядом с собой — не качаем второй раз.
    pt01_corpus = HERE.parent / "pt01" / "corpus.txt"
    if pt01_corpus.exists():
        return pt01_corpus.read_text(encoding="utf-8")
    print(f"Скачиваю корпус в {CORPUS} ...")
    urlretrieve(CORPUS_URL, CORPUS)
    return CORPUS.read_text(encoding="utf-8")


class Tokenizer:
    """BPE из первой работы: слияния применяются по рангам, граница слова это </w>."""

    def __init__(self, merges: list, all_words: list[str]):
        chars = {ch for w in all_words for ch in w}
        chars.add("</w>")
        symbols = sorted(chars)
        seen = set(symbols)
        for a, b in merges:
            symbol = a + b
            if symbol not in seen:
                seen.add(symbol)
                symbols.append(symbol)
        self.id2token = symbols
        self.token2id = {s: i for i, s in enumerate(symbols)}
        self.ranks = {tuple(m): i for i, m in enumerate(merges)}
        self.merges = merges

    @property
    def vocab_size(self) -> int:
        return len(self.id2token)

    @functools.lru_cache(maxsize=None)
    def encode_word(self, word: str) -> tuple[int, ...]:
        return tuple(self.token2id[s] for s in PT01.apply_bpe(word, self.ranks))

    def encode_words(self, words: list[str]) -> list[int]:
        stream: list[int] = []
        for w in words:
            stream.extend(self.encode_word(w))
        return stream

    def encode_text(self, text: str) -> list[int]:
        return self.encode_words(PT01.get_all_words(text))

    def decode(self, ids: list[int]) -> str:
        out = []
        for i in ids:
            token = self.id2token[i]
            if token.endswith("</w>"):
                out.append(token[: -len("</w>")] + " ")
            else:
                out.append(token)
        return "".join(out).strip()


# ---------------------------------------------------------------- модель

class CausalSelfAttention(nn.Module):
    """Внимание по формуле из lectures/02: QK^T/sqrt(d_k), маска, softmax, взвешенная сумма."""

    def __init__(self, d_model: int, n_heads: int, context: int):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model должно делиться на n_heads")
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        mask = torch.tril(torch.ones(context, context, dtype=torch.long)).bool()
        self.register_buffer("mask", mask.view(1, 1, context, context))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, seq, d_model = x.shape
        heads, head_dim = self.n_heads, self.head_dim
        q, k, v = self.qkv(x).split(d_model, dim=2)
        q = q.view(batch, seq, heads, head_dim).transpose(1, 2)
        k = k.view(batch, seq, heads, head_dim).transpose(1, 2)
        v = v.view(batch, seq, heads, head_dim).transpose(1, 2)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(head_dim)
        scores = scores.masked_fill(~self.mask[:, :, :seq, :seq], float("-inf"))
        weights = F.softmax(scores, dim=-1)
        out = (weights @ v).transpose(1, 2).contiguous().view(batch, seq, d_model)
        return self.proj(out)


class Block(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, context: int):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads, context)
        self.ln2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.ff(self.ln2(x))
        return x


class TinyGPT(nn.Module):
    def __init__(self, vocab_size: int, context: int = CONTEXT, d_model: int = D_MODEL,
                 n_layers: int = N_LAYERS, n_heads: int = N_HEADS, d_ff: int = D_FF):
        super().__init__()
        self.context = context
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(context, d_model)
        self.blocks = nn.ModuleList(
            [Block(d_model, n_heads, d_ff, context) for _ in range(n_layers)]
        )
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        _, seq = idx.shape
        positions = torch.arange(seq, device=idx.device)
        x = self.tok_emb(idx) + self.pos_emb(positions)
        for block in self.blocks:
            x = block(x)
        return self.head(self.ln_f(x))


# ---------------------------------------------------------------- обучение

def make_batch(stream: np.ndarray, offsets: list[int], context: int, device: str):
    xs = np.stack([stream[o:o + context] for o in offsets])
    ys = np.stack([stream[o + 1:o + context + 1] for o in offsets])
    return (torch.from_numpy(xs).long().to(device),
            torch.from_numpy(ys).long().to(device))


@torch.no_grad()
def evaluate_loss(model: TinyGPT, stream: np.ndarray, offsets: list[int], context: int,
                  device: str) -> float:
    model.eval()
    x, y = make_batch(stream, offsets, context, device)
    logits = model(x)
    loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
    model.train()
    return float(loss)


def lr_at(step: int, total: int, base_lr: float) -> float:
    if step < WARMUP:
        return base_lr * (step + 1) / WARMUP
    return base_lr  # после разогрева держим постоянный шаг


# ---------------------------------------------------------------- генерация

@torch.no_grad()
def _generate_ids(model: TinyGPT, prompt_ids: list[int], max_new_tokens: int,
                  temperature: float = 1.0, top_p: float | None = None,
                  device: str = "cpu", generator: torch.Generator | None = None) -> list[int]:
    model.eval()
    ids = list(prompt_ids)
    new_ids: list[int] = []
    for _ in range(max_new_tokens):
        window = ids[-model.context:]
        x = torch.tensor([window], dtype=torch.long, device=device)
        logits = model(x)[0, -1].float()
        if temperature == 0:
            nxt = int(torch.argmax(logits))
        else:
            logits = logits / temperature
            if top_p is not None:
                sorted_logits, sorted_idx = torch.sort(logits, descending=True)
                probs = F.softmax(sorted_logits, dim=-1)
                cumulative = torch.cumsum(probs, dim=-1)
                drop = cumulative - probs >= top_p
                sorted_logits = sorted_logits.masked_fill(drop, float("-inf"))
                probs = F.softmax(sorted_logits, dim=-1)
                full = torch.zeros_like(probs)
                full.scatter_(0, sorted_idx, probs)
                nxt = int(torch.multinomial(full, 1, generator=generator))
            else:
                probs = F.softmax(logits, dim=-1)
                nxt = int(torch.multinomial(probs, 1, generator=generator))
        ids.append(nxt)
        new_ids.append(nxt)
    model.train()
    return new_ids


def generate(prompt: str, max_new_tokens: int, temperature: float = 1.0,
             top_p: float | None = None) -> dict:
    """Генерация для обученной модели текущего прогона.

    temperature=0 означает жадный выбор, top_p ограничивает хвост распределения.
    Возвращает текст продолжения, номера новых токенов и их число.
    """
    if MODEL is None or TOKENIZER is None:
        raise RuntimeError("модель ещё не обучена: generate() вызывается после обучения")
    device = next(MODEL.parameters()).device
    prompt_ids = TOKENIZER.encode_text(prompt)
    if not prompt_ids:
        raise ValueError("затравка не содержит слов")
    generator = torch.Generator(device=device)
    generator.manual_seed(SEED)
    ids = _generate_ids(MODEL, prompt_ids, max_new_tokens, temperature, top_p, str(device), generator)
    return {
        "text": TOKENIZER.decode(ids),
        "ids": ids,
        "n_tokens": len(ids),
    }


def first_repeat(ids: list[int], n: int = 4) -> int | None:
    """Позиция первой четверки подряд идущих токенов, уже встречавшейся раньше."""
    seen = set()
    for i in range(n, len(ids) + 1):
        gram = tuple(ids[i - n:i])
        if gram in seen:
            return i - n
        seen.add(gram)
    return None


# ---------------------------------------------------------------- оценка на отложенной части

def eval_models(model: TinyGPT, tokenizer: Tokenizer, train_words: list[str],
                eval_words: list[str], alpha: float, device: str) -> dict:
    # Счетчики: биграммы со сглаживанием, как в первой работе.
    lm = PT01.BigramLM(alpha=alpha)
    lm.fit(train_words)
    nats_bigram = 0.0
    tokens_bigram = 0
    for v, w in zip(eval_words, eval_words[1:]):
        nats_bigram -= math.log(lm.prob(v, w))
        tokens_bigram += 1

    # Трансформер: весь поток токенов отложенной части, оценка по всем позициям, кроме первой.
    stream = np.array(tokenizer.encode_words(eval_words), dtype=np.int64)
    nats_tiny = 0.0
    tokens_tiny = 0
    model.eval()
    with torch.no_grad():
        for start in range(0, len(stream) - 1, CONTEXT):
            chunk = stream[start:start + CONTEXT + 1]
            if len(chunk) < 2:
                break
            x = torch.from_numpy(chunk[:-1]).long().unsqueeze(0).to(device)
            y = torch.from_numpy(chunk[1:]).long().unsqueeze(0).to(device)
            logits = model(x)
            nats_tiny += float(F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                                               y.reshape(-1), reduction="sum"))
            tokens_tiny += int(y.numel())
    model.train()

    words = len(eval_words)
    return {
        "words": words,
        "bigram": {
            "tokens": tokens_bigram,
            "nats_total": round(nats_bigram, 4),
            "nats_per_word": round(nats_bigram / words, 4),
            "ppl_per_word": round(math.exp(nats_bigram / words), 4),
            "alpha": alpha,
        },
        "tiny": {
            "tokens": tokens_tiny,
            "nats_total": round(nats_tiny, 4),
            "nats_per_word": round(nats_tiny / words, 4),
            "ppl_per_word": round(math.exp(nats_tiny / words), 4),
        },
    }


# ---------------------------------------------------------------- главный сценарий

def main() -> None:
    global MODEL, TOKENIZER

    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true", help="быстрый режим для CI")
    ap.add_argument("--bpe", type=Path, default=DEFAULT_BPE, help="путь к bpe.json из работы 1")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    ARTIFACTS.mkdir(exist_ok=True)
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)
    device = args.device
    rng = np.random.default_rng(SEED)

    steps = 200 if args.fast else 2000
    batch = 16 if args.fast else 32
    eval_every = 25 if args.fast else 100
    sample_steps = [0, 50, 100, steps] if args.fast else [0, 100, 500, steps]
    sample_tokens = 60
    gen_tokens = 40 if args.fast else 80
    eval_words_n = 300 if args.fast else 2000
    sample_steps = sorted(set(sample_steps))

    # 1. Данные: корпус -> слова -> BPE -> поток токенов.
    text = load_corpus()
    all_words = PT01.get_all_words(text)
    split = int(len(all_words) * 0.9)
    train_words, val_words = all_words[:split], all_words[split:]

    bpe = json.loads(args.bpe.read_text(encoding="utf-8"))
    merges = bpe["merges"]
    tokenizer = Tokenizer(merges, all_words)
    TOKENIZER = tokenizer

    train_stream = np.array(tokenizer.encode_words(train_words), dtype=np.int64)
    val_stream = np.array(tokenizer.encode_words(val_words), dtype=np.int64)

    # 2. Модель.
    model = TinyGPT(tokenizer.vocab_size)
    model.to(device)
    MODEL = model
    n_params = model.n_params()
    print(f"параметров: {n_params:,}; словарь: {tokenizer.vocab_size}; "
          f"токенов train/val: {len(train_stream)}/{len(val_stream)}")

    # 20 фиксированных окон из отложенной части для кривой обучения.
    val_offsets = rng.integers(0, len(val_stream) - CONTEXT - 1, size=20).tolist()
    train_offsets_0 = rng.integers(0, len(train_stream) - CONTEXT - 1, size=batch).tolist()

    curve: list[dict] = []
    curve.append({
        "step": 0,
        "train_loss": round(evaluate_loss(model, train_stream, train_offsets_0, CONTEXT, device), 4),
        "val_loss": round(evaluate_loss(model, val_stream, val_offsets, CONTEXT, device), 4),
    })

    # 4. Образцы по шагам: шаг 0 до первого обновления.
    samples: list[dict] = []

    def add_sample(step: int) -> None:
        gen = torch.Generator(device=device)
        gen.manual_seed(SEED + step)
        prompt_ids = tokenizer.encode_text(PROMPT)
        ids = _generate_ids(model, prompt_ids, sample_tokens, temperature=0.8,
                            device=device, generator=gen)
        samples.append({"step": step, "text": f"{PROMPT} {tokenizer.decode(ids)}".strip()})

    add_sample(0)

    # 3. Обучение.
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    interval_loss = 0.0
    interval_count = 0
    started = time.time()
    for step in range(1, steps + 1):
        lr = lr_at(step - 1, steps, LR)
        for group in optimizer.param_groups:
            group["lr"] = lr

        offsets = rng.integers(0, len(train_stream) - CONTEXT - 1, size=batch).tolist()
        x, y = make_batch(train_stream, offsets, CONTEXT, device)
        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        interval_loss += float(loss)
        interval_count += 1

        if step in sample_steps:
            add_sample(step)

        if step % eval_every == 0 or step == steps:
            curve.append({
                "step": step,
                "train_loss": round(interval_loss / interval_count, 4),
                "val_loss": round(evaluate_loss(model, val_stream, val_offsets, CONTEXT, device), 4),
            })
            interval_loss = 0.0
            interval_count = 0
    train_minutes = (time.time() - started) / 60

    # 5. Генерация руками в четырех режимах.
    runs = []
    modes = [
        ("greedy", 0.0, None),
        ("t0.7", 0.7, None),
        ("t1.5", 1.5, None),
        ("top_p0.9", 1.0, 0.9),
    ]
    for name, temperature, top_p in modes:
        result = generate(PROMPT, gen_tokens, temperature=temperature, top_p=top_p)
        run = {
            "name": name,
            "temperature": temperature,
            "top_p": top_p,
            "text": result["text"],
            "ids": result["ids"],
            "n_tokens": result["n_tokens"],
        }
        if name == "greedy":
            run["loop_start"] = first_repeat(result["ids"])
        runs.append(run)

    # 6. Счетчики против трансформера.
    evaluation = eval_models(model, tokenizer, train_words, val_words[:eval_words_n],
                             ALPHA_BIGRAM, device)

    # Артефакты.
    tiny_config = {
        "vocab_size": tokenizer.vocab_size,
        "d_model": D_MODEL,
        "n_layers": N_LAYERS,
        "n_heads": N_HEADS,
        "d_ff": D_FF,
        "context": CONTEXT,
        "n_params": n_params,
        "steps": steps,
        "batch": batch,
        "lr": LR,
        "seed": SEED,
        "train_tokens": int(len(train_stream)),
        "val_tokens": int(len(val_stream)),
        "bpe_merges": len(merges),
        "train_minutes": round(train_minutes, 2),
        "device": device,
    }
    (ARTIFACTS / "tiny_config.json").write_text(
        json.dumps(tiny_config, ensure_ascii=False, indent=2), encoding="utf-8")
    with open(ARTIFACTS / "train_curve.csv", "w", encoding="utf-8", newline="") as f:
        f.write("step,train_loss,val_loss\n")
        for row in curve:
            f.write(f"{row['step']},{row['train_loss']},{row['val_loss']}\n")
    (ARTIFACTS / "samples.json").write_text(
        json.dumps({"prompt": PROMPT, "temperature": 0.8, "samples": samples},
                   ensure_ascii=False, indent=2), encoding="utf-8")
    (ARTIFACTS / "generation.json").write_text(
        json.dumps({"model": "tiny", "prompt": PROMPT, "max_new_tokens": gen_tokens,
                    "runs": runs}, ensure_ascii=False, indent=2), encoding="utf-8")
    (ARTIFACTS / "eval.json").write_text(
        json.dumps(evaluation, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"готово: {train_minutes:.1f} мин, "
          f"val_loss {curve[-1]['val_loss']:.3f}, "
          f"нат/слово tiny {evaluation['tiny']['nats_per_word']:.3f} "
          f"против bigram {evaluation['bigram']['nats_per_word']:.3f}")


if __name__ == "__main__":
    main()
