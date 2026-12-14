# Ai Dub

Local, voice-cloned dubbing of foreign-language video into English.

Ai Dub takes a film or episode (Japanese, Korean, Mandarin, Cantonese, …) and
adds an **"English (AI dub)"** audio track to the file:

- every speaker keeps their own voice, cloned from their own lines, with the
  emotion of the original line;
- each line starts with the original performance and runs at its natural
  length;
- the original music, effects, laughs, gasps, songs and lines already in
  English are kept as they were, and the scene's background stays steady
  under the English voices;
- the English script comes from subtitles: by default the subtitle in the
  spoken language, translated with a person's English subtitle as a guide for
  names and meaning, with speech recognition filling the gaps;
- a 5.1 original gets a 5.1 English track;
- subtitle tracks are added for languages the file has none in.

Everything runs locally on your own GPU. No audio or text is sent to any
cloud service. The only outside contact is subtitle lookups through your own
Bazarr (optional) and the one-time model downloads.

> For personal use with media you own. The dub clones real actors' voices:
> don't distribute dubbed files. Added tracks are labelled "AI dub" and carry
> a version stamp.

![The review page: the episode, its subtitles with the voice each line will be dubbed in, and a timeline of voices, songs and speakers](docs/images/review.png)

**Documentation**

| | |
|---|---|
| [Setup](docs/setup.md) | Requirements, installing with Docker, Docker Compose or Unraid, first run, updating, backups |
| [Configuration](docs/configuration.md) | `config.yaml`, keys, environment variables, per-show settings, the settings worth knowing |
| [Troubleshooting](docs/troubleshooting.md) | Jobs that wait, skip or fail; model installs; Bazarr; disk space; dubs that sound wrong |

## Screenshots

All screenshots use a made-up demo library.

| | |
|---|---|
| ![Queue page](docs/images/queue.png) | ![Adding episodes, with each file's languages and the language filter](docs/images/add.png) |
| **Queue**: what's waiting for you, what's next, pause | **Add episodes**: each file's audio and subtitle languages, and the language filter |
| ![Check screen](docs/images/check.png) | ![History grouped by show](docs/images/history.png) |
| **Check** a finished dub before its original is deleted | **History**, grouped by show |
| ![A show's voices](docs/images/show.png) | |
| **Shows**: each character's cloned voice references | |

## How it works

```
ingest → separate dialogue from music & effects → find scenes → who speaks when
→ speech recognition → sound events → subtitles (find, sync, score) → align lines
→ who is talking on screen (optional) → the show's voice bank → [review] → English
script (local LLM) → one take a line → back-check (failed lines voiced again) → choose takes → shorten
lines that don't fit → restore full bandwidth → mix → listen back → deliver (new
file) → [check]
```

Each step is checkpointed: a job that is stopped or interrupted (a container
restart, say) carries on from its first unfinished step.

### Where the English comes from

A dub from subtitles is far more accurate than one from the speech, so the script
follows a person's subtitles:

1. **A subtitle in the spoken language and an English one** (the usual case): the
   spoken-language subtitle is translated line by line, with the English subtitle shown
   alongside each line as a guide. Names are spelled as the English subtitle spells them.
   In blind listening this kept more of what was said than the English subtitle alone,
   which is often shortened. Set `subtitles.prefer: english` to dub the English subtitle
   word for word instead.
2. **Only an English subtitle**: it is dubbed word for word.
3. **No English subtitle** (in the file, next to it or from Bazarr): the file waits under
   **Waiting for you** as soon as it is added, before any work starts. Choose a subtitle
   in another language to translate, search Bazarr, or allow a dub from the speech for
   that one file. A file whose English subtitle turns out not to match the speech waits
   too, though that can only be told after its speech is analysed.

Speech a subtitle doesn't cover (a line no one subtitled, a narrator) is recognised and
translated. Each line starts with the original and runs at its natural length; a line
that would make the next one late is sped up a little first.

### How the English is voiced and mixed

- **Whose voice.** Two ways, chosen on the Settings page, per show (Shows → Settings) or per title:
  the actors' own voices, cloned from the film (the default), or **house voices**:
  each character gets a voice of Ai Dub's own, designed to suit them from what the
  original tells (gender, age range, pitch, pace, loudness, liveliness, usual mood)
  and kept for every episode. House voices copy nothing of the actors. Qwen3-TTS designs
  each voice; Fish Audio Drama 3 speaks every line in it, with the original line's emotion
  as a direction ([angry]), so a character stays one person. It follows the original's
  timing (long lines are sped up). On a 32 GB card Drama 3 is slow (about a quarter of real
  time, hours a film); `voice.house.speaker: qwen` has Qwen3-TTS speak them in minutes.
- **One actor, one voice.** Speakers are told apart per scene and then linked across the
  film by voice, by the face that is talking (when "Who is talking on screen" is
  installed), and by folding the last few seconds of a speaker into the main speaker
  they sound like.
- **Takes.** Each line is voiced twice, usually from the speaker's own clip, with the original
  line's emotion, and each take is listened back to: the one whose words come back right
  is kept. If no take passes but one is nearly right, it is used and flagged for a listen
  rather than leaving the line in the original language.
- **Clean ends.** The quiet start and end of each take are trimmed, but not a final
  consonant that is still sounding. Loud takes are turned down before the voice model
  would cut them off at full scale.
- **The mix.** Under each English line the original voice is removed, and the scene's
  own background noise is filled back in so it doesn't dip when a voice starts. Lines are
  brought to the scene's usual level and evened out within themselves, so one speaker
  isn't much louder than the next. On a 5.1 film whose surround channels carry the
  speech (as reverb, say), those are cleaned too, or the original voice stays behind the
  dub as an echo.
- **Listen back.** The finished track is heard once more before delivery: a silent or
  mostly unclear track stops the job with the original untouched.

### Models

| Step | Default model | Licence |
|---|---|---|
| Dialogue separation | MelBand-RoFormer via [audio-separator](https://github.com/nomadkaraoke/python-audio-separator) | MIT tool; weights per their authors |
| Diarization (who speaks when) | [Nemotron 3 Diarization](https://huggingface.co/nvidia/Nemotron-3-Diarization) | OpenMDW-1.1 |
| Voice matching | [SpeechBrain ECAPA](https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb) | Apache-2.0 |
| Gender / age range | [audeering wav2vec2 age-gender](https://huggingface.co/audeering/wav2vec2-large-robust-24-ft-age-gender) | CC-BY-NC-SA-4.0 (non-commercial) |
| Text similarity (subtitle vs speech) | [LaBSE](https://huggingface.co/sentence-transformers/LaBSE) | Apache-2.0 |
| Speech recognition + word timing | [Qwen3-ASR 1.7B + ForcedAligner 0.6B](https://github.com/QwenLM/Qwen3-ASR) | Apache-2.0 |
| Japanese speech recognition (words; timed by the aligner above) | [Haas-ja-v1.0](https://huggingface.co/third-intelligence/Haas-ja-v1.0) | Apache-2.0 |
| Sound events / emotion / sung pitch | [SenseVoice-Small](https://github.com/FunAudioLLM/SenseVoice), FCPE | FunASR model licence; FCPE MIT |
| Who is talking on screen (optional) | [Light-ASD](https://github.com/Junhua-Liao/Light-ASD), [YuNet and SFace](https://github.com/opencv/opencv_zoo) | MIT, MIT, Apache-2.0 |
| Picture subtitles (PGS OCR) | [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR) PP-OCRv6 (ONNX, CPU) | Apache-2.0 |
| Translation | [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B), 4-bit, on [vLLM](https://github.com/vllm-project/vllm) | Apache-2.0 |
| Voice cloning | [IndexTTS-2.5](https://github.com/index-tts/index-tts) | bilibili Model Use License |
| Bandwidth extension | [FlashSR](https://github.com/jakeoneijk/FlashSR_Inference) | no licence declared by its authors |
| House and generic voices (designed) | [Qwen3-TTS VoiceDesign and Base](https://github.com/QwenLM/Qwen3-TTS) | Apache-2.0 |
| House voices, spoken with direction | [Fish Audio Drama 3](https://huggingface.co/fishaudio/drama-3) | Fish Audio Community License (free for personal use; no imitating a real person without consent, so house voices only) |

**No model is included in this repository or the Docker image.** Each model
is downloaded from its official source when you install it from the
**Models** page, and runs in its own Python environment inside the container.
Check each model's licence before you install it. Models can be swapped in
`config.yaml`; a model that is chosen but not installed stops the job with a
clear error rather than silently using another.

## Your files are safe

- A job never re-encodes, changes or deletes the original. The new file is
  written next to it under a temporary name and checked: every track, chapter
  and attachment is present, the durations are equal, and it decodes at the
  start and end. Only then does the new file take the original's name. The
  original is set aside as `<name>.<ext>.aidub-original`.
- A set-aside original is deleted only when you say so: **✓ Keep the dub** on
  the Check tab, or **Delete** on the **Originals** page. Nothing deletes
  it on a timer.
- Files that already have English audio are skipped. So are files whose
  untagged audio turns out to be English, and files already dubbed by Ai Dub
  (unless you tick **Redo**).
- Existing subtitle tracks are never replaced.
- Ai Dub can only see the media folders you mount and list in its config.

## Quick start

You need an NVIDIA GPU (built on a 32 GB card), Docker with the NVIDIA
container runtime, and about 100 GB of disk for models. [Setup](docs/setup.md)
has the details, Docker Compose and Unraid.

```bash
docker run -d --name ai-dub --runtime=nvidia --restart unless-stopped \
  -e NVIDIA_VISIBLE_DEVICES=all -e PUID=99 -e PGID=100 -e TZ=America/Los_Angeles \
  -p 8790:8790 \
  -v /path/to/appdata:/config \
  -v /path/to/models:/models \
  -v /path/to/work:/work \
  -v /path/to/movies:/media/movies \
  -v /path/to/shows:/media/shows \
  -v /path/to/anime:/media/anime \
  ghcr.io/pingpongshow/ai-dub:latest
```

Then open `http://<server>:8790`:

1. **Models**: **Install all missing** (about 50 GB of downloads; one at a
   time, each with a log), then **Make generic voices** once.
2. **Settings**: optionally switch on Bazarr and give it its API key, then
   restart the container.
3. **Queue**: browse your media, tick files (or **Add all…** for a folder),
   and add them.

## Using it

### Queue

Browse the mounted media folders, tick episodes, and add them. Each file shows
its audio and subtitle languages, including subtitle files next to it.

**Search** (the box above the list) looks through every media folder at once:
type any words of a film's or show's name, in any order. Dots, underscores and
capitals don't matter, so "woman in the dunes" finds `Woman.in.the.Dunes.1964.mkv`,
and a folder's name counts for the files in it. The language filter applies to
the results too.

The language filter above the list does two things:

- **Audio in**: shows only files with audio in that language. Files whose audio
  doesn't say its language are under **Unknown**, not under every language; the
  count next to the filter says how many of those it hides.
- **Hide if it already has audio in**: hides files that already have, for
  example, English audio. A dub Ai Dub added counts, and so does a title that's
  in the queue or already dubbed.

**Select all here** and **Add all…** follow the filter. Options when adding:

- **Show**: guessed from the folder name. Episodes of the same show share
  voices, a glossary and rules.
- **Audio track** and **Language**: when the file has several tracks, or the
  track isn't tagged.
- **More choices → Stop to review before dubbing**: normally a film is dubbed
  straight through and checked once it's dubbed. Choose Always (or Only if
  something needs a look) to stop before anything is translated; tick the box
  to make it the show's setting.
- **Redo**: dub a file that Ai Dub has already dubbed.

One job runs at a time, in queue order; move jobs up or down to reorder. Each card shows its
step (for example 7/18), an estimated time left (once a few dubs have
finished), and **Log**, which opens a panel that stays until you close it.
**⏸ Pause the queue** lets the current job finish and starts nothing new
until you resume, even across restarts.

**Start now** on a waiting title runs it next, even while the queue is paused, so you
can dub one or two titles and leave the rest waiting. It shows **Starting next** until it
starts; **Don't start** puts it back in line. A title started this way can also finish
after its review while the queue stays paused.

**Waiting for you** at the top lists episodes paused for review, files that need a
subtitle choice, and dubs waiting to be checked.

### Review (before dubbing)

By default a film is dubbed straight through: the review screen is where you
check it once it's dubbed. Only a film without English subtitles stops first, to
ask whether to dub it from the speech. A job can also be set to stop once Ai Dub
has worked out the songs and the speakers, before it translates or voices
anything (review mode Always or When unsure). The review screen has:

- a small preview of the episode with its subtitles;
- a timeline of what keeps the original sound (songs, openings, credits),
  with Ai Dub's reasons;
- every subtitle with the voice it will be dubbed in;
- the speakers, with gender, age and voice;
- a **Needs a look** list of what Ai Dub was unsure of, red until decided;
- a **Kept** list of everything that stays in the original: songs, your marks,
  lines with no words, voices under music, crowds, English lines, and after a
  dub the lines left in Japanese;
- a **Songs** list of every section tagged as a song.

You can:

- drag or add regions;
- set a subtitle, line, region or flagged stretch to keep, dub or song;
- mark a song with **♪ Mark a song** (or the I and O keys);
- give a line to another speaker, and rename or merge speakers;
- write your own English for a line;
- **Remove** a line (Delete): nobody speaks there, neither the dub nor the original
  voice, and the music and effects stay. **Keep original** (K) is the other choice:
  the original voice plays;
- dub a subtitle Ai Dub found no voice under: type its English, or press D. The
  nearest speaker says it unless you choose another.

Then press **Start dubbing**. Openings and endings marked here can apply to
every episode of the show.

Keys: Space play/pause · ←/→ seek 1 s (Shift: 5 s) · K keep · D dub · S song
· N/P next/previous flag · I/O song start/end · C reviewed part starts here · V reviewed to here · X undo the last reviewed part · Shift+X unlock from here on · Z zoom ·
Delete removes the selected line or region.

**Marking parts reviewed.** As you work through a title, press **✓ Reviewed to
here** (V). What you watched, from where you started (or the end of the last
reviewed part, if later) to the playhead, is marked reviewed; the part ends after
the line that's playing, not in the middle of it. Jump ahead (more than 15 s)
and the next part starts where you landed, so you can mark several parts with
gaps between them and the skipped stretches stay open. The button shows the
part it would mark. To mark a part exactly, press **C** (⇤ Start here) at its
beginning and **V** at its end; press C again at the same spot to clear it. A
reviewed part shows as a green band on the timeline; what isn't reviewed yet is
yellow there, on the strip under it and in the subtitle list, so it's easy to
find when you come back. Pressed V by mistake? **↶ Undo** (X) opens again just
the stretch that press added (a part it joined onto stays reviewed), and puts
back the start you set and any lines it took off the Redo list; press it again
for the press before. For a part marked in an earlier visit, put the playhead
inside it and use **Unlock from here on** (Shift+X) or **Unlock up to here**:
only that side opens again, cut at the line that's playing. A reviewed part is locked:

- nothing in it can be changed (songs, subtitles, speakers, English), and its
  lines can't be put on the Redo list;
- N/P and the lists pass over it: its flags count as decided, and its check
  moments as ticked;
- **Redub with these changes** keeps its lines as they are in the current dub
  (the English, the voice and the takes) and dubs only the rest again.

Click the band to see the part, and **Unlock** it to change it again. Reviewed
parts are saved at once, without **Save**, and **Discard my changes** leaves
your choices inside them alone.

The review is available after a dub too, and that is where you check it
(below).

### Check (after dubbing)

When a dub finishes, Ai Dub deletes its working files but keeps a small
preview and the review data. Then it asks you to check the dub, on the same
review page: it opens on its **Check** tab, and **Hear** gains a **Dub**
choice beside the original. Nothing is left off the Check tab's three lists:

- **To check**: lines left in the original language, subtitles nothing voiced,
  lines hard to hear in the mix, takes with an unclear word (including nearly
  right takes used instead of leaving the original), doubtful voices, two
  people sharing a line, late lines.
- **Songs**: each kept song or title sequence, as one row.
- **Notes**: everything else worth knowing (lines sped up, subtitles that differ
  from the speech, lines voiced from their own clip).

Tick each one off as you go. For each, **A/B** plays the original and then the
dub (key A). N/P move through the list.

Before any of this, the **Listen back** step has already heard the finished
track: a track silent while the original plays, or one where most lines can't be
made out, stops the job with the original untouched.

A line that came out wrong is fixed in **Details**: click its moment on the
Check tab, or any line on the Subtitles tab or the timeline.

- **↻ Redo this line** voices it again; type new English first to change the
  words, including on the Subtitles tab (**✎ Change English**).
- **🎭 Revoice…** (next to a subtitle's chip on the Subtitles tab, and in
  Details) is for a line said in the wrong tone or emotion: pick calm, happy,
  sad, melancholic, angry, afraid, surprised or disgusted, and Redo voices it
  that way instead of copying the original line's delivery (how strongly:
  `speak.tone_strength`). "The original's tone" just gives it a new take. The
  choice is kept for a later redub of the whole episode.
- **Dub it** and **Keep original** (D and K) put a line on the Redo list, or take
  it out: also one kept in the original, one you took out before, and one where
  nothing was heard but a subtitle has words.
- One line said under two subtitles shows on one of their rows; the other points
  to it.
- A word said wrongly everywhere goes under **Settings → Pronunciation**
  (`gyoza = gyoh zah`): only the voice changes, the subtitles keep the word.
  "sake" (the drink) is built in. Redo the lines already dubbed.
- **Try the other voice** voices it from its own clip instead of the speaker's
  usual voice, or the other way round.
- The speaker's name opens the list of speakers, each with their voice clip to
  hear (▶). Give the line to the right one, or to a new speaker.
- If a line sounds right in the original and is that speaker, **Make this line
  their voice**: its audio becomes the clip they are voiced from (kept, so it is
  used first, here and in later episodes), and their lines using the usual voice
  go on the Redo list with it.

Every line you change goes on one list, saved as you type: it's still there after a
reload, an update or on another computer, until you press Redo. English you typed is
never reworded or shortened, and a line you asked for again is dubbed with its best
take even when none passes the check (flagged), not left in the original.
**↻ Redo** at the top voices just those
lines again, each with four fresh takes; every other line keeps its voice, and the
dub comes back to be checked.

Then choose one, at the top of the page:

- **✓ Keep the dub**: deletes the set-aside original and the working files,
  and shows how much space that frees.
- **Put the original back**: deletes the dub.
- **Redub with these changes**: for changes to songs, subtitles or what is kept,
  puts the original back and dubs the episode again from its review step,
  without redoing the analysis.

Older dubs without review data still have a check page of their own, with
**Redo with review** to put the original back and queue the episode again with
a review stop.

To turn the check off, see [`verify.enabled`](docs/configuration.md#settings-worth-knowing).

### Other pages

- **History**: finished jobs grouped by show, with average time and how much
  was left in the original language. Earlier attempts at an episode are
  folded under the latest.
- **Shows**: one page per show, with four tabs:
  - **Settings**: honorifics, style and the show's rules.
  - **Episodes**: every file in the show's folders and its state; queue the
    rest from here.
  - **Voices**: rename and merge characters, hear their references, and see
    "sound like the same person?" suggestions.
  - **Glossary**: names and terms, edited in place.
- **Originals**: set-aside files with their sizes and the free disk space;
  restore or delete them. An original whose dub you haven't checked yet says
  so.
- **Models**: install, reinstall and view logs per model.
- **Settings**: dub voices, review mode, Bazarr, keys, and the effective configuration.
- **🔔**: what finished, failed or is waiting for you.

## Development

```bash
python3.12 -m venv .venv && .venv/bin/pip install -e ".[dev]" pillow
.venv/bin/pytest -q            # needs ffmpeg; mkvmerge and rubberband optional
```

The tests run the whole pipeline on generated media with stand-in workers
(`tests/fakes`), so they need no GPU or models. CI runs the same tests on
every push and builds the image from `main`.

Command line (inside the container: `docker exec -it ai-dub aidub …`):

| Command | What it does |
|---|---|
| `aidub serve` | The web UI and queue (what the container runs) |
| `aidub doctor [worker…]` | Checks each model is installed, starts, and sees the GPU |
| `aidub setup [worker…] [--download] [--force]` | Builds model environments (and downloads weights) |
| `aidub voices [--force]` | Designs the generic minor-speaker voices |
| `aidub originals list\|scan\|restore\|delete ID… [--yes]` | Set-aside files |
| `aidub run FILE --preview 5m --output out.mkv` | Dubs the first minutes into a separate file; the source is untouched |

Layout:

- `aidub/`: pipeline steps, queue, API.
- `aidub/default_config.yaml`: every setting with its default.
- `workers/`: one folder per model, each with its own requirements and
  `worker.json`.
- `web/`: the UI, plain JS with no build step.
- `tests/` and `docker/`.
- `dev/`: tools for re-running steps on copies and blind listening comparisons
  (see [dev/README.md](dev/README.md)); not part of the image's app.

Settings were chosen by blind listening tests on real films: unlabelled versions
were marked without knowing which setting made which. The results are
noted next to the settings in `default_config.yaml`.

## Credits

Ideas borrowed from [OpenDub](https://github.com/estebanstifli/OpenDub)
(per-line audio, resumable steps, no silent fallbacks) and
[VideoLingo](https://github.com/Huanshere/VideoLingo) (translate → reflect →
rewrite, glossary extraction). Neither is included or run.

## Licence

MIT for this code ([LICENSE](LICENSE)). Each model has its own licence (see
the table above).
