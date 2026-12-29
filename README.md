# Build a RAG chatbot, then tune it

The code of the course video. You build a chatbot that answers money questions from 5,000 forum posts and names its
sources, you measure how good it is, and then you use RapidFire AI Converge to find better settings.

RAG means *retrieval-augmented generation*: search for the right text first, then let the model answer from it.

## What you need

- Python 3.12 (the version we tested) and about 3 GB of free disk space. No graphics card. On Ubuntu or Debian, also run
  `sudo apt-get install -y python3-venv`.
- A Linux or Mac terminal. We tested on Linux; on Windows, use WSL.
- An OpenAI API key. The costs below are what we measured; yours may differ a little.
- For the tuning part only: Linux with [Docker](https://docs.docker.com/engine/install/) that works without `sudo` (check
  with `docker ps`), 24 GB of memory (8 GB is the least it accepts), another 10 GB of free disk space, VS Code, and a
  RapidFire AI Converge license key (ask sales@rapidfire.ai).

## Part 1: the chatbot

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
printf "OpenAI API key: "; read -rs OPENAI_API_KEY; export OPENAI_API_KEY
```

Run the scripts in this order. Each needs the ones before it.

| Command | What it does | Time | Cost |
|---|---|---|---|
| `python ask_plain.py` | Asks the model a question with no forum posts | seconds | under 1 cent |
| `python get_data.py` | Downloads the posts and questions into `data/` | 1 minute | free |
| `python try_embeddings.py` | Shows how a computer compares meaning | seconds | free |
| `python build_index.py` | Cuts the posts into chunks and builds the search index | 2 to 10 minutes | free |
| `python search.py` | Searches the posts, without a model answering | seconds | free |
| `python chatbot.py` | The chatbot. An empty line ends it | seconds | under 1 cent a question |
| `python evals.py practice first` | Scores the chatbot on the 256 practice questions | 3 minutes | about 40 cents |
| `python evals.py exam before` | Scores your first settings on the 648 exam questions. Run it once, just before Part 2 | about 8 minutes | about $1 |

`evals.py` takes the question set (`practice` or `exam`) and a name for the result, and saves every answer, score and
reason in `data/<set>_<name>.json`.

**Practice and exam.** Try things on the practice questions as often as you like. Keep the exam for the end: once you
have tuned on a question, a good score on it proves little.

**These files are the finished version.** In the video, the reranker arrives in section 4. To see the miss of section 3 and the video's
first scores, change line 5 of `chatbot.py` to `from search import config, find_chunks`.

**The settings you tune are in `config.json`.** If you change `chunk_size` or `chunk_overlap`, run `build_index.py` again.
Any other change works at once. `search_type` can be `similarity` or `mmr`.

You may see a warning about a missing `HF_TOKEN`. It is harmless: the models here are public. (The video hides it, with
`export HF_HUB_VERBOSITY=error`.)

## Part 2: tune it with Converge

Converge runs in Docker and keeps its files in `~/rapidfireai-docker`. That folder belongs to the container's own user, so
copying into it needs `sudo`.

**1. Score the exam once with your first settings**, so that you have something to compare with:

```bash
python evals.py exam before
```

**2. Install and start Converge.** The steps below are complete. More details are on its
[getting-started page](https://converge-docs.rapidfire.ai/latest/getting-started/index.html), which asks you to sign in:

```bash
bash <(curl -fsSL https://converge.trial.rapidfire.ai/install/rapidfireai-converge.sh) start
```

The first start downloads about 1 GB. Then it asks for your license key, an optional Hugging Face token (press Enter to
skip it), and a new password for the dashboard. Wait for `Converge is running.` If your computer has an NVIDIA graphics
card, add `--mode linux-cpu` after `start`: this project does not need the card, and the download is much smaller. Add it every time
you run `start`, because the script does not remember it.

**3. Copy your project into Converge's folder.** `~/rag-chatbot` is the project folder in the video. Use the name of
yours, and keep the `/` after it. The folder must hold `converge_tuning.ipynb` from this repository and the `data/` that
`get_data.py` made.

```bash
sudo rsync -a --exclude .venv --exclude __pycache__ --chown=1001:1001 ~/rag-chatbot/ ~/rapidfireai-docker/rapidfireai/tutorial_notebooks/fiqa-rag-bot
```

`--exclude .venv` leaves out 2 GB that the container does not need. `--chown` gives the copy to the container's user, so
that the notebook can save files there. If `rsync` is missing, run `sudo apt-get install -y rsync`. Copying a second time
replaces the files in the container, your notebook with its results included.

**4. Open the notebook in VS Code.**

1. Install the *Dev Containers* extension. If Converge runs on another machine, connect to that machine with
   *Remote - SSH* first.
2. Press F1, choose *Dev Containers: Attach to Running Container...*, and pick `rapidfire`. A new window opens.
3. In the new window, choose *File > Open Folder* and enter `/data/rapidfireai/tutorial_notebooks/fiqa-rag-bot`.
4. Open `converge_tuning.ipynb`. Install the *Python* and *Jupyter* extensions when VS Code offers them.
5. Choose *Select Kernel > Python Environments > venv* (`/opt/venv/bin/python`).

No VS Code? Open <http://localhost:8850> in a browser, then `tutorial_notebooks/fiqa-rag-bot/converge_tuning.ipynb`. Use
VS Code or the browser, not both.

**5. Run the cells from top to bottom.** Watch the runs at <http://localhost:8853>, signed in as `admin`. Plan for 30
minutes to an hour, and longer on a small computer. The 8 runs cost about $5 in API calls. The Assistant, Autopilot and
every clone cost extra. Keep VS Code open and the computer awake until `run_evals` is done: closing the window ends the
runs.

**6. Ask the Assistant, or switch on Autopilot.** Both need a language model of their own, and you set it up once:

1. On the dashboard, open *AI Gateway > Create endpoint*. Give it a name, choose *OpenAI* and `gpt-5.4`, and enter your key.
2. Open your experiment, select the gear in the Assistant's panel, choose that endpoint, and save.

Ask about `top_n`, the search or the model. The Assistant does not see chunk sizes: for those, compare the runs' own pages, or
the results table at the end of the notebook. That table does not show the reranker or the token limit, which a clone may change:
open the clone's page on the dashboard to see them. The export cell prints every setting of the winner.

For Autopilot, keep its form as it is and type the video's two rules into the last field:

```text
Clones do not count toward the active cap. Let every run finish half of its shards before stopping it.
```

- The first rule is there because the form allows five active runs, and you start with eight. Without it, Autopilot may make no
  clone until some of them are done.
- The second is there because Autopilot can be wrong. In our tests it twice tried to stop a promising clone after its first shard,
  and once it did. You can resume a stopped run from its *IC Ops* button.

A stopped run finishes the shard it is on. If that was its last one, it ends as `COMPLETED`, not `STOPPED`. Autopilot's limits stay on
the experiment after you switch it off, so a clone that you order in the chat can still be refused.

**7. Bring the winner home.** The notebook writes `best_config.json` beside itself. In a terminal on your own computer
(not in the container's window), in your project folder:

```bash
source .venv/bin/activate
printf "OpenAI API key: "; read -rs OPENAI_API_KEY; export OPENAI_API_KEY
```

Then:

```bash
cp config.json config_before.json &&
cp ~/rapidfireai-docker/rapidfireai/tutorial_notebooks/fiqa-rag-bot/best_config.json config.json &&
python build_index.py &&
python evals.py exam after
```

The video types the winning values by hand; the second `cp` takes the whole file. You can skip `build_index.py` if `chunk_size` and
`chunk_overlap` did not change. If the second `cp` says `Permission denied`, put `sudo` in front of it. Your winner can differ from
the video's: the models do not give the same answer twice, and several settings score almost the same.

**8. Stop Converge** when you are done:

```bash
bash <(curl -fsSL https://converge.trial.rapidfire.ai/install/rapidfireai-converge.sh) stop
```

Your runs stay in `~/rapidfireai-docker`, and the `start` command brings Converge back. That folder also holds your
license key and your OpenAI key, so do not share it.

### If something goes wrong

| What you see | What to do |
|---|---|
| `An experiment with the same name already exists` | You ran the notebook before. The new experiment is `exp1-fiqa-rag_1`: open that one on the dashboard |
| Accuracy is 0 for every run, and "Graded" is 0 too | The key is wrong, or your account cannot use `gpt-6-luna`, `gpt-6.1-terra` or `gpt-5.4-mini`. Converge keeps the first key you typed, so typing a new one in the notebook is not enough: also change `my_openai_key` on the dashboard, under *AI Gateway > API Keys*. Then restart the kernel and run from the top |
| "Graded" is well below 256 | Some API calls failed, often because of your account's rate limit. Do not use the `best_config.json` of such a run. Lower `rpm_limit` and `tpm_limit` in the models cell to your account's own limits, and run again |
| `evals.py` stops with `RateLimitError` or a timeout | One API call failed, and nothing was saved. Change `ThreadPoolExecutor(8)` in `evals.py` to `ThreadPoolExecutor(2)`, and run the same command again |
| A cell fails while it downloads a model | Add a free Hugging Face token: run the `start` command again with `--ask-token` at the end, attach again, and run from the top |
| `No such file or directory: 'data/posts.jsonl'` | Run `python get_data.py` in your project, then copy the project again |
| A script fails with an import or package error | A newer package may have changed. On Linux, install the video's exact versions: `pip install -r requirements-lock.txt` |
| The notebook cannot be saved | Run `sudo chown -R 1001:1001 ~/rapidfireai-docker/rapidfireai/tutorial_notebooks/fiqa-rag-bot` |

## What the scores mean

| Score | The question it answers |
|---|---|
| Precision | Of the posts the bot read, how many are right? |
| Recall | Of the right posts, how many did the bot read? |
| F1 Score | One number for both |
| MRR | How near the top is the first right post? |
| NDCG@5 | Are the right posts at the top of the first five? |
| Accuracy | Does the answer agree with the right posts? A second model decides |

### What the video got

| Settings | Questions | Precision | Recall | Accuracy |
|---|---|---|---|---|
| Plain search, `top_n` 2 | 256 practice | 0.457 | 0.414 | 0.727 |
| With the reranker, `top_n` 2 | 256 practice | 0.438 | 0.396 | 0.754 |
| With the reranker, `top_n` 5 | 256 practice | 0.280 | 0.551 | 0.832 |
| Converge's best run: `top_n` 8 | 256 practice | 0.207 | 0.637 | 0.875 |
| **Before:** the reranker, `top_n` 2 | 648 exam | 0.441 | 0.407 | **0.758** |
| **After:** the best run's settings | 648 exam | 0.196 | 0.596 | **0.869** |

The reranker alone showed no clear gain: the search scores fell a little, and it fixed 32 answers and broke 25. With `top_n` 5 the gain is clear.

On the exam, the new settings fixed 90 answers and broke 18. That gain of 11 points is much larger than chance would explain (give or take
3 points). `extras/best_config_video.json` holds the winning settings. The best run was not one of the first eight: it is the clone ordered in the
Assistant's chat. Second, with 0.852, came a clone that Autopilot made: it searched for 30 chunks and not 15, and scored about the same as
the run it copied (0.848). Another chunk size or the other model did not help on this data.

Your own scores will differ by a point or two, because the models do not give the same answer twice.

Three things to keep in mind:

- "Right" means that the dataset lists the post as an answer to that question. A good post that is not on the list counts as wrong.
- Our collection has 5,000 posts, and the full one has 57,638. A smaller collection is easier to search, so do not compare
  these scores with published FiQA results.
- The grader is a model and makes mistakes. When we graded 100 answers three times, 13 got a different grade at least
  once, but the averages stayed close.

To compare your own results as the video does, with the range that chance leaves open and the answers fixed and broken:

```bash
pip install matplotlib
python extras/make_plots.py scores exam before after
```

Give it a question set and the names you used with `evals.py`. It needs `data/<set>_<name>.json` for each. The video compares
`practice first rerank top5`.

## The files

| File | What is in it |
|---|---|
| `requirements.txt`, `requirements-lock.txt` | The packages, and the exact versions of the video |
| `ask_plain.py`, `try_embeddings.py` | Two short experiments |
| `get_data.py` | Makes `posts`, `practice` and `exam` in `data/` |
| `config.json` | The settings you tune: chunks, search, `top_n`, model, answer length |
| `build_index.py`, `search.py`, `rerank.py` | Chunks, search, and a second look at the search results |
| `prompt.py`, `chatbot.py` | The instructions to the model, and the chat |
| `metrics.py`, `judge.py`, `evals.py` | The scores, the grader, and the script that runs both |
| `converge_tuning.ipynb` | The Converge notebook |
| `extras/best_config_video.json` | The winning settings of the video |
| `extras/make_plots.py` | Draws the course's plots from your own data (needs `pip install matplotlib`) |

The notebook is the course version of RapidFire AI's `rf-tutorial-rag-fiqa.ipynb`. It differs in these ways: OpenAI models in
place of models that need a graphics card; 5,000 posts and 256 questions; stricter instructions, which tell the model to use only the
posts; each post counted once in the scores; an Accuracy score from a grading model; and a cell that saves the best settings. The
notebook keeps its vectors in FAISS, and the scripts use the simpler store that comes with LangChain. With the same settings,
both get nearly the same search scores.

## The data

[FiQA](https://sites.google.com/view/fiqa/) is a public set of questions and forum posts about money, made for a 2018
challenge. `get_data.py` downloads the [BeIR copy](https://huggingface.co/datasets/BeIR/fiqa) from Hugging Face; this
project does not include it. Check its license before you use it in a product. The answers are for learning, not
financial advice.

## License

The code in this repository is under the [Apache License 2.0](LICENSE). The license covers this code only: the FiQA data, the models and
RapidFire AI Converge have their own terms.
