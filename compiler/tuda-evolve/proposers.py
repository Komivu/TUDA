"""Who writes the variants. Each proposer takes the prompt and leaves .cpp
files in the run's inbox; tuda_evolve.py gates whatever it returns.

  dir        an agent outside this process (a coding agent in a terminal, a
             person): the prompt is written to INBOX/prompt.md and the .cpp
             files already in INBOX are taken (and moved to INBOX/done).
  command    any program: the prompt on stdin, the reply on stdout.
  anthropic  the Claude API (the `anthropic` package), streaming with
             adaptive thinking. It costs money per call, so it runs only with
             --yes-spend. Credentials: ANTHROPIC_API_KEY, or `ant auth login`.
  replay     a saved reply (for tests).

A reply holds one or more ```cpp blocks; the first line of each should be
`// IDEA: ...`.
"""
import os
import re
import shutil
import subprocess

BLOCK = re.compile(r"```(?:cpp|c\+\+)\s*\n(.*?)```", re.S)


def split_reply(text):
  return [b if b.endswith("\n") else b + "\n" for b in BLOCK.findall(text)]


def _write(blocks, inbox, tag):
  out = []
  for i, b in enumerate(blocks):
    p = os.path.join(inbox, f"{tag}-{i}.cpp")
    with open(p, "w") as f:
      f.write(b)
    out.append(p)
  return out


def run(kind, prompt, inbox, a):
  os.makedirs(inbox, exist_ok=True)
  if kind == "dir":
    with open(os.path.join(inbox, "prompt.md"), "w") as f:
      f.write(prompt)
    files = sorted(os.path.join(inbox, n) for n in os.listdir(inbox) if n.endswith(".cpp"))
    done = os.path.join(inbox, "done")
    os.makedirs(done, exist_ok=True)
    out = []
    for p in files:
      q = os.path.join(done, os.path.basename(p))
      shutil.move(p, q)
      out.append(q)
    if not out:
      print(f"wrote {inbox}/prompt.md; put variants (*.cpp) in {inbox} and run again")
    return out
  if kind == "command":
    if not a.command:
      raise SystemExit("--proposer command needs --command")
    p = subprocess.run(a.command, shell=True, input=prompt, capture_output=True, text=True)
    if p.returncode:
      raise SystemExit(f"proposer command failed: {p.stderr[-1000:]}")
    return _write(split_reply(p.stdout), inbox, "cmd")
  if kind == "replay":
    with open(a.replay) as f:
      return _write(split_reply(f.read()), inbox, "replay")
  if kind == "anthropic":
    if not a.yes_spend:
      raise SystemExit("--proposer anthropic calls the paid Claude API; pass --yes-spend")
    return _write(split_reply(ask_claude(prompt, a.model)), inbox, "claude")
  raise SystemExit(f"unknown proposer {kind}")


def ask_claude(prompt, model="claude-opus-5-5"):
  import anthropic  # pip install anthropic
  client = anthropic.Anthropic()
  with client.beta.messages.stream(
      model=model,
      max_tokens=64000,
      thinking={"type": "adaptive"},
      output_config={"effort": "high"},
      betas=["server-side-fallback-2026-07-01"],
      fallbacks="default",
      messages=[{"role": "user", "content": prompt}],
  ) as stream:
    msg = stream.get_final_message()
  if msg.stop_reason == "refusal":
    raise SystemExit("the model declined the request")
  return "".join(b.text for b in msg.content if b.type == "text")
