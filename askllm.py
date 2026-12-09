"""

    TASK 6 AIEA NEURON EXPLAINATION
        Asks 9 questions to an open LLM model and saves the answers to results.json / results.md

        - 3 open ended questions
        - 3 reasoning questions
        - 3 reasoning questions where the answer must be T / F

"""

import argparse
import json
import re
import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# 1) open ended questions 
OPEN_ENDED = [
    "Write a detailed summary of the causes, major events, and consequences of the "
    "French Revolution. Organize your answer chronologically.",
    "Describe the Apollo 11 mission from launch to splashdown, and explain why it "
    "was historically significant for science and for society.",
    "Explain how the invention of the printing press changed European society, "
    "covering religion, science, politics, and literacy.",
]

# 2) reasoning questions
REASONING = [
    # Task A: transitive ordering
    """You solve ordering puzzles using these RULES:
1. Each statement "X is taller than Y" means X > Y.
2. If X > Y and Y > Z, then X > Z (transitivity).
3. Think step by step, then finish with "Answer: <name>".

EXAMPLE 1
Puzzle: Anna is taller than Ben. Ben is taller than Carl. Who is the tallest?
Reasoning: Anna > Ben and Ben > Carl, so Anna > Ben > Carl. The tallest is Anna.
Answer: Anna

EXAMPLE 2
Puzzle: Dina is shorter than Eli. Eli is shorter than Fay. Who is the tallest?
Reasoning: Dina < Eli and Eli < Fay, so Dina < Eli < Fay. The tallest is Fay.
Answer: Fay

NOW SOLVE
Puzzle: Maria is taller than Paul. Lena is shorter than Paul. Omar is taller than Maria. Who is the shortest?
""",
    # Task B: custom symbolic rule (letter-shift cipher)
    """You decode messages using these RULES:
1. Every letter in the coded word was shifted FORWARD by 2 in the alphabet (A->C, B->D, ... Y->A, Z->B).
2. To decode, shift every letter BACKWARD by 2.
3. Show the letter-by-letter work, then finish with "Answer: <word>".

EXAMPLE 1
Coded: ECV
Work: E-2=C, C-2=A, V-2=T
Answer: CAT

EXAMPLE 2
Coded: FQI
Work: F-2=D, Q-2=O, I-2=G
Answer: DOG

NOW SOLVE
Coded: UWP
""",
    # Task C: arithmetic word problem with a fixed method
    """You solve word problems with these RULES:
1. Extract the quantities.
2. Write the equation.
3. Compute and finish with "Answer: <number>".

EXAMPLE 1
Problem: A box holds 6 apples. Tom has 4 boxes and eats 5 apples. How many apples are left?
Quantities: 6 per box, 4 boxes, 5 eaten.
Equation: 6*4 - 5 = 24 - 5 = 19
Answer: 19

EXAMPLE 2
Problem: A pack has 10 pens. Sue buys 3 packs and gives away 7 pens. How many pens does she have?
Quantities: 10 per pack, 3 packs, 7 given away.
Equation: 10*3 - 7 = 30 - 7 = 23
Answer: 23

NOW SOLVE
Problem: A tray holds 12 cookies. Raj bakes 5 trays and sells 18 cookies. How many cookies does he have left?
""",
]

# 3) one word response reasoning 
ONE_WORD = [
    # (question, expected answer) - expected answer is only used for scoring in the report
    ("All mammals are warm-blooded. Whales are mammals. Is the following statement "
     "True or False: Whales are warm-blooded.", "true"),
    ("If it rains, the ground gets wet. The ground is wet. Is the following statement "
     "True or False: It must have rained.", "false"),
    ("Q: I have 3 apples, eat 1, and buy 4 more. How many apples do I have, written as a "
     "single English word?", "six"),
]
ONE_WORD_SYSTEM = (
    "You are a strict classifier. Reply with EXACTLY ONE WORD and nothing else: "
    "no punctuation, no explanation."
)

# CODE SEPERATION LINE 

def load_model(model_id: str, use_4bit: bool):
    print(f"Loading {model_id} ...")
    tok = AutoTokenizer.from_pretrained(model_id)
    kwargs = dict(device_map="auto")
    if use_4bit:
        from transformers import BitsAndBytesConfig
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16)
    else:
        kwargs["torch_dtype"] = torch.float16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    model.eval()
    return tok, model


def chat(tok, model, user_msg, system=None, max_new_tokens=512, temperature=0.7):
    content = f"{system}\n\n{user_msg}" if system else user_msg
    messages = [{"role": "user", "content": content}]
    inputs = tok.apply_chat_template(
        messages, add_generation_prompt=True, return_tensors="pt", return_dict=True
    ).to(model.device)
    gen_kwargs = dict(max_new_tokens=max_new_tokens,
                      pad_token_id=tok.eos_token_id)
    if temperature > 0:
        gen_kwargs.update(do_sample=True, temperature=temperature, top_p=0.9)
    else:
        gen_kwargs.update(do_sample=False)
    with torch.no_grad():
        out = model.generate(**inputs, **gen_kwargs)
    new_tokens = out[0][inputs["input_ids"].shape[1]:]
    return tok.decode(new_tokens, skip_special_tokens=True).strip()


def first_word(text: str) -> str:
    m = re.search(r"[A-Za-z]+", text)
    return m.group(0).lower() if m else ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mistralai/Mistral-7B-Instruct-v0.2")
    ap.add_argument("--4bit", dest="use_4bit", action="store_true")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    tok, model = load_model(args.model, args.use_4bit)
    results = []

    def record(category, question, answer, secs, expected=None):
        results.append(dict(category=category, question=question, answer=answer,
                            expected=expected, seconds=round(secs, 1)))
        print(f"\n=== [{category}] ===\nQ: {question[:200]}...\nA: {answer}\n({secs:.1f}s)")

    # 1) open-ended
    for q in OPEN_ENDED:
        t = time.time()
        a = chat(tok, model, q, max_new_tokens=700, temperature=0.7)
        record("open-ended", q, a, time.time() - t)

    # 2) reasoning
    for q in REASONING:
        t = time.time()
        a = chat(tok, model, q, max_new_tokens=300, temperature=0.0)
        record("reasoning-fewshot", q, a, time.time() - t)

    # 3) one word response reasoning
    for q, expected in ONE_WORD:
        t = time.time()
        raw = chat(tok, model, q, system=ONE_WORD_SYSTEM, max_new_tokens=5, temperature=0.0)
        record("reasoning-one-word", q, first_word(raw), time.time() - t, expected)

    with open(f"{args.out}.json", "w") as f:
        json.dump(dict(model=args.model, results=results), f, indent=2)
    with open(f"{args.out}.md", "w") as f:
        f.write(f"# Results ({args.model})\n\n")
        for i, r in enumerate(results, 1):
            f.write(f"## {i}. {r['category']}\n\n**Question:**\n\n{r['question']}\n\n"
                    f"**Answer:**\n\n{r['answer']}\n\n")
            if r["expected"]:
                f.write(f"*Expected:* {r['expected']}\n\n")
    print(f"\nSaved {args.out}.json and {args.out}.md")


if __name__ == "__main__":
    main()