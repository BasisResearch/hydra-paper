"""IOI prompts and their ABC controls, with the token index of every name role.

Each prompt names an indirect object (IO) and a subject (S) at a place, and the
model has to finish it with IO. The ABC control replaces S's second mention
with a third name, which breaks the coreference the IOI circuit reads.
"""

import random

import torch

from hydra.datasets.patch_dataset import PatchDataset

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


def _get_name_idxs(prompts, tokenizer, idx_types, prepend_bos=False):
    """Return token-position tensors for each semantic name role."""
    name_idx_dict = {k: [] for k in idx_types}

    for prompt in prompts:
        words = prompt["text"].split(" ")
        toks = tokenizer.tokenize(" ".join(words[:-1]))
        for idx_type in idx_types:
            if idx_type == "S2":
                # second mention of S: search from the end
                target_tok = tokenizer.tokenize(" " + prompt["S"])[0]
                idx = len(toks) - toks[::-1].index(target_tok) - 1
            elif idx_type == "C":
                # C occupies the second subject slot: search from the end
                target_tok = tokenizer.tokenize(" " + prompt["C"])[0]
                idx = len(toks) - toks[::-1].index(target_tok) - 1
            else:
                # IO, S: first occurrence
                target_tok = tokenizer.tokenize(" " + prompt[idx_type])[0]
                idx = toks.index(target_tok)
            name_idx_dict[idx_type].append(idx)

    return {k: int(prepend_bos) + torch.tensor(v) for k, v in name_idx_dict.items()}


def _get_word_idxs(prompts, word_list, tokenizer, prepend_bos=False):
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


def _get_idx_dict(prompts, tokenizer, toks, prepend_bos=False, abc=False):
    """Build a dict mapping semantic roles -> token-position tensors.

    IOI indices: IO, S (first mention), S2 (second mention of S).
    ABC indices: IO, S (first name in S position), C (different name in S2 position).
    """
    if abc:
        idx_types = ["IO", "S", "C"]
    else:
        idx_types = ["IO", "S", "S2"]

    name_idxs = _get_name_idxs(prompts, tokenizer, idx_types, prepend_bos=prepend_bos)
    # PatchDataset._end_positions reads the last non-pad position directly, so
    # it needs no prepend_bos offset. Name lookups re-tokenize the raw text
    # without the BOS column, so they add the offset back by hand; this works
    # straight off toks instead. A BOS at position 0 is always the row's head,
    # never its last non-pad position.
    end_idxs = PatchDataset._end_positions(toks, tokenizer)
    punct_idxs = _get_word_idxs(prompts, [",", "."], tokenizer, prepend_bos=prepend_bos)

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


class IOIDataset(PatchDataset):
    """Tokenized prompts plus ``word_idx``, the token position of each role.

    ``word_idx`` holds ``end``, ``starts``, ``punct`` and one entry per name
    role (``IO``, ``S``, and either ``S2`` or ``C``), each with ``-1``/``+1``
    neighbours. Slicing returns another ``IOIDataset`` over the sliced prompts.
    """

    def __init__(
        self,
        prompts: list[dict],
        tokenizer=None,
        prepend_bos: bool = False,
        abc: bool = False,
    ):
        self.prompts = prompts
        self.records = prompts  # alias: what PatchDataset.__getitem__ slices
        self.abc = abc
        self.N = len(prompts)
        self.prepend_bos = prepend_bos

        if tokenizer is None:
            tokenizer = PatchDataset.default_tokenizer()
        self.tokenizer = tokenizer

        # The last word is the answer the model has to predict, so it never
        # reaches the tokenizer.
        self.sentences = [" ".join(p["text"].split()[:-1]) for p in self.prompts]

        self.toks = PatchDataset._pad_tokenize(self.sentences, self.tokenizer, prepend_bos)

        self.word_idx = _get_idx_dict(
            self.prompts,
            self.tokenizer,
            self.toks,
            prepend_bos=prepend_bos,
            abc=abc,
        )

        # Token IDs for the IO (correct) and S (incorrect) names, used for logit evaluation.
        self.correct_tokenIDs = [PatchDataset._first_content_token(self.tokenizer, " " + p["IO"]) for p in self.prompts]
        self.incorrect_tokenIDs = [
            PatchDataset._first_content_token(self.tokenizer, " " + p["S"]) for p in self.prompts
        ]

        self.max_len = max(len(self.tokenizer(p["text"]).input_ids) for p in self.prompts)

        self._ctor_kwargs = {"tokenizer": self.tokenizer, "prepend_bos": self.prepend_bos, "abc": self.abc}


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


def make_ioi_dataset(N=500, tokenizer=None, prepend_bos=False, template=None, seed=None):
    """Return (clean, alternative).

    One random template fills every prompt in both datasets. Pass ``template``
    to fix the choice and ``seed`` to make the names reproducible.

    clean holds IOI prompts over the 40 names in ``NAMES_STAR``, alternative
    holds ABC prompts over the 59 in ``NAMES_PRIME``. The two lists are
    disjoint, so no name appears in both datasets.
    """
    if seed is not None:
        random.seed(seed)
    if template is None:
        template = random.choice(IOI_TEMPLATES)

    ioi_prompts = gen_prompts(template, NAMES_STAR, N, abc=False)
    abc_prompts = gen_prompts(template, NAMES_PRIME, N, abc=True)

    clean = IOIDataset(ioi_prompts, tokenizer=tokenizer, prepend_bos=prepend_bos, abc=False)
    alternative = IOIDataset(abc_prompts, tokenizer=tokenizer, prepend_bos=prepend_bos, abc=True)

    return clean, alternative
