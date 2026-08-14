import random

import torch
from transformers import AutoTokenizer

NAMES_STAR = [
    "Tyler",
    "Stephen",
    "Shannon",
    "David",
    "Kevin",
    "Anthony",
    "Christopher",
    "Katherine",
    "Ryan",
    "Sean",
    "Travis",
    "James",
    "Jeremy",
    "Lindsay",
    "Tiffany",
    "Vanessa",
    "Crystal",
    "Lauren",
    "Samantha",
    "Adam",
    "Aaron",
    "Scott",
    "Richard",
    "Melissa",
    "Bryan",
    "Sara",
    "Christine",
    "Daniel",
    "Christina",
    "Mary",
    "Erin",
    "Jeffrey",
    "Danielle",
    "Amber",
    "Bradley",
    "Michelle",
    "Kristen",
    "John",
    "Timothy",
    "Brian",
]

NAMES_PRIME = [
    "Rachel",
    "Laura",
    "Justin",
    "Kelly",
    "Rebecca",
    "Gregory",
    "Amanda",
    "Steven",
    "Lisa",
    "Kimberly",
    "Jessica",
    "Brandon",
    "Kyle",
    "Emily",
    "Nathan",
    "Stephanie",
    "Jacob",
    "Nicole",
    "Jennifer",
    "Joshua",
    "Jonathan",
    "Amy",
    "Patrick",
    "Samuel",
    "Sarah",
    "Paul",
    "Brittany",
    "Jose",
    "William",
    "Michael",
    "Cody",
    "Charles",
    "Courtney",
    "Benjamin",
    "Katie",
    "Nicholas",
    "Angela",
    "Lindsey",
    "Erica",
    "Jamie",
    "Elizabeth",
    "Heather",
    "Jesse",
    "Allison",
    "Ashley",
    "Mark",
    "Andrea",
    "Robert",
    "Dustin",
    "Alexander",
    "Joseph",
    "Jason",
    "Eric",
    "Megan",
    "Thomas",
    "Alicia",
    "Matthew",
    "Andrew",
    "Kenneth",
]

PLACES = [
    "store",
    "garden",
    "restaurant",
    "school",
    "hospital",
    "office",
    "house",
    "station",
]

OBJECTS = [
    "ring",
    "kiss",
    "bone",
    "basketball",
    "computer",
    "necklace",
    "drink",
    "snack",
]

# ---------------------------------------------------------------------------
# Templates
# ---------------------------------------------------------------------------

BABA_TEMPLATES = [
    "Then, [B] and [A] were working at the [PLACE]. [B] decided to give a [OBJECT] to [A]",
    "After [B] and [A] went to the [PLACE], [B] gave a [OBJECT] to [A]",
    "When [B] and [A] got a [OBJECT] at the [PLACE], [B] decided to give it to [A]",
]

# ABBA: swap A and B in the first clause only
ABBA_TEMPLATES = []
for _t in BABA_TEMPLATES:
    first_clause = True
    chars = list(_t)
    for j in range(1, len(_t) - 1):
        if _t[j - 1 : j + 2] == "[B]" and first_clause:
            chars[j] = "A"
        elif _t[j - 1 : j + 2] == "[A]" and first_clause:
            first_clause = False
            chars[j] = "B"
    ABBA_TEMPLATES.append("".join(chars))

IOI_TEMPLATES = BABA_TEMPLATES + ABBA_TEMPLATES

# ---------------------------------------------------------------------------
# Prompt generation
# ---------------------------------------------------------------------------


def gen_prompts(template, names, N, abc=False):
    """Generate N prompts by filling a template with random names/places/objects.

    For IOI (abc=False): [A]=IO, [B]=S. S appears twice (coreference).
    For ABC (abc=True):  [A]=IO, first [B]=S, second [B]=C (a third name,
                         breaking the coreference).
    """
    k = 3 if abc else 2
    # sample N sets of k distinct names
    name_sets = random.sample(names, k) if N == 1 else [random.sample(names, k) for _ in range(N)]
    if N == 1:
        name_sets = [name_sets]
    places = random.choices(PLACES, k=N)
    objects = random.choices(OBJECTS, k=N)

    prompts = []
    for i in range(N):
        name_1, name_2 = name_sets[i][0], name_sets[i][1]
        place, obj = places[i], objects[i]

        text = template.replace("[PLACE]", place).replace("[OBJECT]", obj)
        text = text.replace("[A]", name_1)

        if abc:
            name_3 = name_sets[i][2]
            text = text.replace("[B]", name_2, 1)
            text = text.replace("[B]", name_3)
        else:
            text = text.replace("[B]", name_2)

        prompt = {
            "text": text,
            "IO": name_1,
            "S": name_2,
            "[PLACE]": place,
            "[OBJECT]": obj,
        }
        if abc:
            prompt["C"] = name_3
        prompts.append(prompt)

    return prompts


# ---------------------------------------------------------------------------
# Token-index helpers
# ---------------------------------------------------------------------------


def get_name_idxs(prompts, tokenizer, idx_types, prepend_bos=False):
    """Return token-position tensors for each semantic name role."""
    name_idx_dict = {k: [] for k in idx_types}

    for prompt in prompts:
        words = prompt["text"].split(" ")
        toks = tokenizer.tokenize(" ".join(words[:-1]))
        for idx_type in idx_types:
            if idx_type == "S2":
                # second mention of S — search from the end
                target_tok = tokenizer.tokenize(" " + prompt["S"])[0]
                idx = len(toks) - toks[::-1].index(target_tok) - 1
            elif idx_type == "C":
                # C occupies the second subject slot — search from the end
                target_tok = tokenizer.tokenize(" " + prompt["C"])[0]
                idx = len(toks) - toks[::-1].index(target_tok) - 1
            else:
                # IO, S — first occurrence
                target_tok = tokenizer.tokenize(" " + prompt[idx_type])[0]
                idx = toks.index(target_tok)
            name_idx_dict[idx_type].append(idx)

    return {k: int(prepend_bos) + torch.tensor(v) for k, v in name_idx_dict.items()}


def get_end_idxs(tokenizer, toks, prepend_bos=False):
    """Find the index of the last real (non-pad) token for each row."""
    pad_id = tokenizer.pad_token_id
    relevant_idx = int(prepend_bos)
    end_idxs = []

    for i in range(toks.shape[0]):
        row = toks[i]
        if pad_id not in row[1:].tolist():
            end_idxs.append(toks.shape[1])
        else:
            nonzers = (row == pad_id).nonzero()
            end_idxs.append(nonzers[relevant_idx][0].item())

    end_idxs = torch.tensor(end_idxs) - 1  # last real token
    return end_idxs


def get_word_idxs(prompts, word_list, tokenizer, prepend_bos=False):
    """Get the token index of the first word from word_list found in each prompt."""
    idxs = []
    tokenized_words = [tokenizer.decode(tokenizer(word)["input_ids"][0]) for word in word_list]
    for prompt in prompts:
        toks = [
            tokenizer.decode(t) for t in tokenizer(prompt["text"], return_tensors="pt", padding=True)["input_ids"][0]
        ]
        idx = None
        for i, w_tok in enumerate(tokenized_words):
            if word_list[i] in prompt["text"]:
                try:
                    idx = toks.index(w_tok)
                    if toks.count(w_tok) > 1:
                        idx = len(toks) - toks[::-1].index(w_tok) - 1
                except ValueError:
                    pass
        if idx is None:
            raise ValueError(f"None of {word_list} found in prompt: {prompt}")
        idxs.append(idx)
    return int(prepend_bos) + torch.tensor(idxs)


def get_idx_dict(prompts, tokenizer, toks, prepend_bos=False, abc=False):
    """Build a dict mapping semantic roles → token-position tensors.

    IOI indices: IO, S (first mention), S2 (second mention of S).
    ABC indices: IO, S (first name in S position), C (different name in S2 position).
    """
    if abc:
        idx_types = ["IO", "S", "C"]
    else:
        idx_types = ["IO", "S", "S2"]

    name_idxs = get_name_idxs(prompts, tokenizer, idx_types, prepend_bos=prepend_bos)
    end_idxs = get_end_idxs(tokenizer, toks, prepend_bos=prepend_bos)
    punct_idxs = get_word_idxs(prompts, [",", "."], tokenizer, prepend_bos=prepend_bos)

    result = {
        "end": end_idxs,
        "starts": torch.zeros_like(end_idxs),
        "punct": punct_idxs,
    }

    for k, v in name_idxs.items():
        result[k] = v
        result[f"{k}-1"] = v - 1
        result[f"{k}+1"] = v + 1

    return result


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------


class IOIDataset:
    def __init__(
        self,
        prompts: list[dict],
        tokenizer=None,
        prepend_bos: bool = False,
        abc: bool = False,
    ):
        self.prompts = prompts
        self.abc = abc
        self.N = len(prompts)
        self.prepend_bos = prepend_bos

        if tokenizer is None:
            self.tokenizer = AutoTokenizer.from_pretrained("gpt2")
            self.tokenizer.pad_token = self.tokenizer.eos_token
        else:
            self.tokenizer = tokenizer

        # Strip the answer token (last word) — the model should predict it,
        # not see it.  Callers no longer need ``toks[:, :-1]``.
        self.sentences = [" ".join(p["text"].split()[:-1]) for p in self.prompts]

        # tokenize the stripped sentences
        texts = [(self.tokenizer.bos_token if prepend_bos else "") + s for s in self.sentences]
        self.toks = torch.tensor(self.tokenizer(texts, padding=True).input_ids, dtype=torch.long)

        # semantic token indices
        self.word_idx = get_idx_dict(
            self.prompts,
            self.tokenizer,
            self.toks,
            prepend_bos=prepend_bos,
            abc=abc,
        )

        # token IDs for the IO and S names (for logit evaluation)
        self.io_tokenIDs = [self.tokenizer.encode(" " + p["IO"])[0] for p in self.prompts]
        self.s_tokenIDs = [self.tokenizer.encode(" " + p["S"])[0] for p in self.prompts]

        self.max_len = max(len(self.tokenizer(p["text"]).input_ids) for p in self.prompts)

    def __len__(self):
        return self.N

    def __getitem__(self, key):
        sliced = self.prompts[key]
        if isinstance(sliced, dict):
            sliced = [sliced]
        return IOIDataset(
            prompts=sliced,
            tokenizer=self.tokenizer,
            prepend_bos=self.prepend_bos,
            abc=self.abc,
        )


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


def make_ioi_dataset(N=500, tokenizer=None, prepend_bos=False, template=None, seed=None):
    """Return (star_dataset, prime_dataset).

    Picks one random template and reuses it for every prompt in both
    datasets. Pass ``template`` to fix the choice. Pass ``seed`` for
    reproducibility.

    star: IOI prompts drawn from NAMES_STAR (2/5 of names).
    prime: ABC prompts drawn from NAMES_PRIME (3/5 of names).
    """
    if seed is not None:
        random.seed(seed)
    if template is None:
        template = random.choice(IOI_TEMPLATES)

    ioi_prompts = gen_prompts(template, NAMES_STAR, N, abc=False)
    abc_prompts = gen_prompts(template, NAMES_PRIME, N, abc=True)

    star = IOIDataset(ioi_prompts, tokenizer=tokenizer, prepend_bos=prepend_bos, abc=False)
    prime = IOIDataset(abc_prompts, tokenizer=tokenizer, prepend_bos=prepend_bos, abc=True)

    return star, prime
