# Building a voice assistant that can listen while it speaks

*Full-duplex coordination with Nemotron 0.6B, LFM3 1.7B, Pocket TTS, and explicit rules.*

A person rarely speaks in neatly separated request-and-response blocks. They
pause to find a word, add a qualification, say “right” while listening, or change
the question halfway through an answer. An assistant has to decide what each of
those moments means while the conversation is still happening.

Consider a simple correction:

> **User:** What is the capital of India?  
> **Assistant:** The capital of India is…  
> **User:** Sorry, I mean England.

Recognizing “England” and knowing its capital are straightforward tasks for the
specialists used here. The difficult part is coordinating the transition. Audio
from the previous answer may already be queued. Recognition of the correction
may arrive after the assistant first hears the new voice. Some of the previous
answer may have reached the speaker, while the rest exists only as generated
text.

A useful architecture has to keep those facts separate.

This design combines three frozen specialists: **Nemotron Speech Streaming
0.6B** for recognition, **Liquid LFM3-1.7B** for response generation, and **Pocket
TTS** for speech synthesis. Around them sits a deterministic coordinator that
controls preparation, commitment, playback, and interruption. The models provide
the content; the coordinator manages its timing and validity.

The central idea is to let listening, answer preparation, and speaking progress
concurrently, with explicit boundaries between them. The assistant can prepare
words while the user is still speaking, hold those words privately, and release
speech only when the available evidence permits it.

![Parallel conversation streams: incoming speech, delayed recognized words, speculative answer preparation, interrupted output, and a replacement answer.](assets/stage1/parallel-streams.svg)

*Figure 1. One conversation viewed as overlapping streams. Recognition trails
captured speech; answer preparation can overlap the question; new user speech
pauses the output before its words are fully recognized. Positions and durations
are illustrative.*

## Assembling the architecture

At the content level, the system is a familiar cascade:

**user audio → recognized words → response text → synthesized audio.**

To make that cascade operate continuously, we add a control path alongside it.
That path observes user activity, recognition progress, transcript changes,
private drafts, and playback status. It decides when a response can be prepared,
when it can become speech, and when existing work has become obsolete.

![High-level architecture: continuous audio feeds recognition and acoustic observations; a conversation coordinator controls private response generation, phrase commitment, synthesis, and playback.](assets/stage1/architecture.svg)

*Figure 2. The content path produces words and audio. The coordination path
controls when that content becomes eligible to progress. Playback confirmation
returns to conversation memory.*

Each specialist has a deliberately narrow responsibility:

| Component | Responsibility | Reason for the choice |
|---|---|---|
| Nemotron Speech Streaming 0.6B | Turn an ongoing audio stream into complete decoded words and processing-progress observations | Incremental recognition lets the coordinator react before an entire conversation turn has been packaged up |
| LFM3-1.7B | Produce a response from recognized user text and valid conversation history | Keeps response generation with an instruction-following text model, while allowing its output to be prepared privately |
| Pocket TTS | Turn a committed phrase into a stream of audio chunks | Supplies speech progressively, so playback can begin and be controlled without waiting for the whole response to finish |
| Acoustic activity detector | Report whether incoming audio currently appears active | Supplies a fast reason to pause output before recognition catches up |
| Rule coordinator | Decide whether to draft, emit, pause, resume, or replace | Makes the relationship between observations and actions explicit |

Keeping the specialists separate makes those boundaries inspectable. A
recognizer can be behind the microphone even when the response model is ready.
A synthesizer can be fast while playback is excessively buffered. A plausible
answer can still be inappropriate to speak because the user has not finished.
The coordinator needs to distinguish those situations.

This is full duplex at the system level: input continues during output, model
work can overlap, and speech remains interruptible. The selected models retain
their existing inference behavior. The conversational timing comes from the
surrounding coordination rules.

## Listening is a continuous process

The first architectural decision is simple: **assistant speech never closes the
recognition path**.

Every accepted microphone frame continues into ASR during drafting, synthesis,
playback, and playback pauses. Stopping recognition while speaking would remove
the very information needed to handle a correction. Listening has its own
lifetime, independent of whether the assistant currently has the floor.

Audio enters in small frames, normally 20 ms. Persistent resampling converts
those samples into the rates needed by the recognition and acoustic branches.
“Persistent” matters here: the conversion carries filter state across frames,
so a packet boundary does not repeatedly become a new audio boundary.

Nemotron's feature extraction follows the same principle. Spectral windows
overlap across incoming packets, including the beginning of the stream. The
recognizer carries its encoder caches and recurrent decoder state forward as new
audio arrives. This preserves an ongoing recognition process instead of
repeatedly treating short packets as unrelated recordings.

The selected encoder chunk setting is 80 ms. That controls the size of a
streaming processing step; it does not promise a complete recognized word every
80 ms. A word can require additional sound, and processing can fall behind
capture.

### Two observations from the same voice

The input supplies two kinds of evidence with different timing and meaning.

**Acoustic activity** answers a narrow, immediate question: does the incoming
signal currently look active? In this design, a fast energy threshold supplies
that observation. It can react before words are available, but it cannot tell
whether a sound is a correction, acknowledgement, background voice, or echo.

**Recognized text** supplies linguistic content later. It can reveal that the
user said “I mean England,” but waiting for that content before taking any
playback action would allow more of the obsolete answer to escape.

The coordinator therefore uses these observations at different levels of
commitment. Acoustic onset can justify a reversible pause. Fresh recognized
words can justify replacing the answer.

That division is a useful engineering compromise: respond quickly to the
possibility of an interruption, then use later evidence to decide what the
interruption means.

## Preparing an answer before choosing to speak

A streaming recognizer can expose a meaningful prefix while the user is still
speaking. For example:

> “What is the capital of…”

The response model can begin preparing an answer from the currently available
context. That work is speculative because the sentence is incomplete. The next
word might be “India,” “England,” or a completely different qualification.

Preparation is useful only if it remains reversible. The architecture therefore
separates three states:

1. **Draft:** private response text that can be replaced or discarded.
2. **Committed:** a bounded phrase selected for synthesis.
3. **Played:** a complete speech segment whose output has been confirmed.

![Three speech states: private draft, committed phrase, and confirmed played text; corrections invalidate unplayed work while conservative history preserves what is known.](assets/stage1/speech-lifecycle.svg)

*Figure 3. Generating text, submitting it for speech, and confirming its output
are distinct transitions. Each transition needs its own evidence.*

The LLM may work ahead in the draft state. It does not get to send each new
word directly to the synthesizer. A separate emission decision controls the
transition into committed speech.

This separation creates room to use early computation without accepting every
early guess as something the assistant has said. If the question changes,
private text can be thrown away. If speech has already begun, only the portion
supported by playback confirmation can affect later conversation memory.

### Bound the speculation

Refreshing a response after every recognized word would waste computation and
cause constant cancellation. The rules therefore debounce updates and limit
speculative revisions. A representative minimum update interval is 240 ms,
with a speculative revision budget of four. When the floor becomes ready for
speech, the rules can still replace a draft that was based on incomplete input.

The draft itself is also bounded. When it grows beyond its allowed lead, the
consumer stops accepting more text until speech commitment creates room.
Backpressure reaches the model worker through bounded queues.

The point is to maintain a useful amount of prepared speech, rather than
letting the language model run arbitrarily far ahead of the conversation.

## Different streams need different clocks

Audio capture, recognition, text generation, and playback do not progress at the
same rate. The architecture gives each a suitable cadence:

| Process | Cadence or trigger | Why |
|---|---|---|
| Audio capture and output packets | Normally 20 ms | Keeps transport and playback control granular |
| Acoustic onset handling | Each capture frame | Allows a prompt pause without waiting for a slower decision cycle |
| Recognition | New audio and available feature windows; selected 80 ms encoder chunks | Preserves continuous decoder state while processing bounded chunks |
| Coordination | Normally every 80 ms | Reconsiders the available conversation state at a regular cadence |
| LLM drafting | As text becomes available, subject to backpressure | Lets answer preparation use available compute without tying every token to an audio frame |
| TTS and playback | Committed phrases, generated chunks, and output receipts | Follows the amount of speech actually produced and consumed |

The coordinator also keeps **audio position** separate from **observation time**.
A recognized word may describe audio captured earlier, but it becomes actionable
only when its recognition event arrives. A pause decision cannot use words that
the recognizer will produce later.

This distinction becomes especially important during an interruption. A word
arriving after the pause might still belong to the previous question. Its input
provenance helps distinguish delayed old input from evidence of fresh speech.
That provenance describes the processed input prefix; it is not precise word
alignment.

## The rules that coordinate the conversation

The coordinator makes four related decisions:

| Decision | Available actions | Meaning |
|---|---|---|
| Floor control | Hold, pause, yield, resume | Continue the current output state, temporarily suspend it, abandon it, or restart it |
| Response preparation | Idle, draft, revise | Keep existing work, start a private response, or replace it |
| Speech emission | Wait, emit | Keep text private or commit a phrase to synthesis |
| Listening acknowledgement | None, acknowledge | Remain silent or produce a short fixed acknowledgement when eligible |

Splitting the decisions allows combinations such as **draft + wait** and
**yield + revise**. The system can decide that a response deserves computation
without deciding that it deserves the speaker.

### Rule 1: draft from meaningful, newly available text

A new transcript revision can trigger drafting once the debounce permits it.
The rules check for meaningful pending content and distinguish short recognized
acknowledgements from a new request.

If the transcript changes while a speculative response is being prepared, the
coordinator can revise it. If the transcript changes while committed output is
being synthesized or played, fresh content can require yielding and replacing
that output.

The revision tracks which input a draft was based on. A fluent draft is not
sufficient evidence of correctness if the user's question has since changed.

### Rule 2: silence must be accompanied by recognition progress

A quiet microphone does not prove that ASR has finished the utterance.

Suppose the user has already said “India,” but the available transcript still
ends at “the capital of.” If the coordinator uses only a silence timer, it could
release speech based on an incomplete question.

For Nemotron, emission eligibility therefore requires all of the following:

- incoming user audio is inactive;
- the configured quiet interval has elapsed;
- the coordinator is not waiting for fresh input after a takeover;
- recognition progress covers the required input tail;
- the decoder has no unfinished lexical word pending.

The required tail reaches through the last active speech and a configured quiet
interval, bounded by the audio actually captured. This provides an observed
processing watermark rather than an assumption that the recognizer is caught up.

Nemotron can emit subword fragments internally. The adapter assembles them into
complete words, holding an unfinished word until a lexical boundary or the
quiet-tail rule closes it. A completed word still does not, by itself, establish
that the user has finished the turn.

The floor's default quiet interval is 640 ms. The recognizer's word-closing quiet
interval is a separate setting. These are conditions that can become true
together, not two delays that must always be added sequentially.

This selected ASR path exposes no semantic VAD, word alignment, or confidence
score. The rule gate uses the progress and word-completion observations it
actually has. It cannot infer that a quiet user has no intention of continuing.

### Rule 3: commit a phrase with enough context to sound coherent

Once emission is eligible, the coordinator extracts a bounded phrase from the
draft. It prefers punctuation and complete word boundaries. If a suitable
boundary has not arrived, it waits for more text or generation completion.

Pocket receives the selected phrase as a complete text input, then streams its
audio output. It does not receive an indefinitely growing sentence one token
at a time in this arrangement.

Phrase size therefore matters. Reinitializing synthesis every two words can
create repeated sentence-final pauses. A longer phrase gives the synthesizer
more prosodic context, while a bound prevents it from accumulating too much
speech that might soon become obsolete.

One setting used for this stack estimates a phrase window of about four seconds
at three words per second: up to roughly twelve complete words. That describes
a text-size budget, not a mandatory four-second wait and not four seconds of
queued audio. Punctuation or a completed short response can yield a smaller
phrase.

Speculative audio synthesis stays disabled. The LLM prepares private text, and
Pocket begins only after commitment. This keeps the amount of irreversible
output work easier to control.

### Rule 4: new voice pauses the current response

When incoming activity begins during output, the fast acoustic path can pause
queued playback before recognized words arrive. It can also pause a response
that is still being synthesized before its first audio packet reaches playback.

A pause preserves the option to resume the same response. It does not declare
that the user has asked a new question.

Audio already rendered into the device path may still finish. The architecture
can stop future queued speech; it cannot pull sound back out of a speaker.
Keeping the output queue small limits the amount still waiting to be rendered.

### Rule 5: distinguish acknowledgement from correction using fresh words

After pausing, the rules inspect newly available text. A short acknowledgement
such as “mhm,” “right,” or “okay,” followed by inactivity, can allow resumption.
New words outside that acknowledgement pattern lead to yielding and preparing
a revised response.

The acknowledgement test is deliberately small: at most three words, all drawn
from a fixed English set. It is an inspectable heuristic, with predictable
limitations. For example, a brief “yes” can have several meanings in ordinary
conversation, and this rule does not understand all of them.

Late words whose provenance belongs before the pause are preserved as text but
are not treated as proof that the new utterance has been recognized. Arrival
order alone is insufficient to establish conversational intent.

### Rule 6: unresolved takeover means cancel and wait

The coordinator cannot remain paused indefinitely. If decisive new words do
not arrive within the takeover interval—800 ms by default—it yields the old
response and waits for fresh ASR.

That wait is essential. Acoustic activity provides a reason to suspend speech,
but it does not provide a new request. Regenerating at that moment would risk
answering the previous question again.

When fresh recognized content arrives, answer preparation can resume against
the updated conversation.

### Rule 7: acknowledgements and explicit requests adjust the timing

A short fixed `Mm-hmm.` can be emitted during sustained user speech when the
other rule conditions and output state permit it. The default duration threshold
is 2,400 ms, with a 4,000 ms cooldown. Earlier decisions take precedence, so
those timers do not guarantee an acknowledgement on every long utterance.

The rules also recognize explicit phrases such as “let me finish” and “don't
interrupt,” increasing the required silence to at least 1,200 ms. This is a
narrow textual accommodation, rather than general interpretation of arbitrary
instructions about conversational timing.

These values are configurable coordination settings. They describe how the
controller behaves, not measured end-to-end response times.

## Following a correction through the pipeline

Return to the question about India. The complete handoff now has a clear
sequence:

1. **Listen and prepare.** Nemotron recognizes an ongoing question. LFM3 may
   start a private answer from the available prefix.
2. **Validate the tail.** The final content arrives. Any obsolete draft is
   revised; quiet-floor and ASR-progress conditions must pass before emission.
3. **Commit and speak.** A phrase goes to Pocket. Its PCM chunks enter bounded
   playback while microphone audio continues into ASR.
4. **Pause on new activity.** The user begins “Sorry, I mean England.” The
   acoustic path suspends output before the whole correction is recognized.
5. **Replace on fresh text.** The correction is identified as new input. The
   coordinator yields the old response and starts a revised one.
6. **Speak the updated answer.** Once the correction's tail and floor conditions
   permit speech, the replacement phrase can become audio.
7. **Remember confirmed output.** Complete played segments enter conversation
   history; interrupted partial segments remain explicitly uncertain.

![Animation showing continuous listening, early drafting, a paused India answer, recognition of the correction, cancellation of obsolete output, and the London response.](assets/stage1/duplex-walkthrough.gif)

*Figure 4. A possible correction path through the rules. Response generation
numbers identify which work remains valid. The animation explains the mechanism;
it is not a recorded interaction or a latency result.
[Static version](assets/stage1/duplex-walkthrough-poster.png).*

The exact response wording is illustrative. The mechanism depends on current
input, generation ownership, and output confirmation, rather than a particular
capital-city example.

## Making cancellation reach the speaker

Canceling a model request is only part of interruption handling. Its text or
audio may already be in another queue.

The architecture assigns each response a **generation ID**, carried by its
private work, committed phrases, and audio packets. Replacing the response
increments that ID, cancels the previous producers, and flushes unplayed output.
Every later delivery must still prove that it belongs to the active generation.

Imagine that generation 2 is being spoken when a correction starts generation
3. A late generation-2 chunk may finish synthesis after cancellation. Its
existence does not make it eligible to reach playback. The generation check
rejects it at the output boundary.

Pause, resume, and flush controls also have higher priority than ordinary audio
messages. A stop command should not have to wait behind the material it is
trying to stop.

Two other details preserve correctness when replacing work. Each new LFM3
request starts with fresh complete model state. LFM3 has hybrid cache state;
rolling back attention alone would leave other state inconsistent with the new
request. The prepared prompt therefore becomes a fresh request rather than an
unsafe partial cache repair.

Pocket's mutable voice state is isolated per phrase. If its installed backend
cannot stop production immediately, the canceled phrase is finished and
discarded before the shared model is reused. Logical cancellation of output
and completion of native model teardown are separate obligations.

## Remembering what actually reached the output

Conversation history affects the next answer, so it must distinguish intended
speech from confirmed speech.

A generated sentence is an intention. A committed phrase is synthesis work.
Queued audio is pending delivery. None of those facts, on its own, proves that
the assistant said the sentence to the user.

The output path therefore reports two different milestones:

**Consumption** means an audio packet has been handed into the rendering path.
Its buffer slot can be reused so the next packet can flow. The packet still
awaits output confirmation.

**Played confirmation** means the output timing contract considers the packet
played. Device timestamps and reported latency support that estimate. Only when
the final packet of a segment is confirmed can the whole segment's text enter
assistant history.

![Animation separating buffer consumption from output confirmation: a freed slot permits more audio while conversation history waits for the final played packet.](assets/stage1/playback-receipts.gif)

*Figure 5. Flow control and conversation memory need different receipts. The
last phase includes completion of the remaining packet. Counts and durations
are illustrative. [Static version](assets/stage1/playback-receipts-poster.png).*

Separating those milestones keeps a small audio queue usable on an output path
with noticeable device latency. Waiting for output confirmation before freeing
every slot can starve playback. Treating consumption as proof of playback would
make conversation history advance too early.

By default, queued audio has a 120 ms target and a 240 ms maximum. This bound
covers queued packets, while output awaiting confirmation is tracked separately.
The pending-confirmation collection is also bounded, so missing receipts cannot
create unlimited bookkeeping.

### Partial speech stays uncertain

Without word alignment, hearing part of a segment does not establish its exact
spoken word prefix. Dividing elapsed audio by an estimated word rate would only
invent that information.

The design therefore remembers complete confirmed segments as assistant
dialogue and stores an interrupted partial segment as structured metadata. That
metadata records the interruption without presenting guessed words as a spoken
sentence. Internal interruption markers are excluded from both LLM dialogue and
TTS input.

A valid output receipt can arrive after cancellation because the device path
was already in flight. It remains associated with its original generation and
is placed before later user turns in history. It cannot release buffer credits
belonging to the replacement response.

A response finishes only when generation and synthesis are done, its private
draft is empty, and both queued output and pending confirmations are empty.
There may still be speech in progress after the queued packets have drained.

These confirmations are output timing estimates. Physical sound at a listener's
ear remains a separate measurement.

## One coherent view of a conversation

All of these mechanisms depend on a consistent ordering of events. If a model
worker, an audio worker, and an interruption handler could each independently
rewrite the conversation, they could disagree about which answer was current.

The architecture gives mutable conversation state one owner: an event reducer.
Workers publish observations and results; the reducer applies them in order,
checks generation ownership, and dispatches the allowed actions.

It keeps distinct records of the latest user transcript, the input revision
behind each draft, committed segments, queued samples, pending output, and
confirmed history. Model work remains asynchronous, while the interpretation of
its results has one authority.

This is also where boundedness becomes part of the conversational design.
Draft text, worker output, playback packets, recognition state, and history all
have limits. Backpressure slows producers when a consumer cannot keep up. An
input discontinuity or sustained overload becomes an explicit failure instead
of an unexplained hole in the user's speech.

The architecture favors correctness over pretending that every session can
continue indefinitely under any load. A failed worker teardown is surfaced;
mutable model state is not reused while an old producer may still be running.

## What this design makes possible—and where it stops

The resulting system can keep listening through its own speech, prepare an
answer before the user finishes, delay commitment until recognition catches up,
and replace an answer when fresh words change the request. Those behaviors come
from coordinated state and explicit rules around ordinary specialist models.

The same boundaries expose its limitations. The LLM receives text, so it does
not directly interpret the user's intonation or other acoustic nuances. Energy
activity can be confused by noise, speaker leakage, or another voice. The
selected recognizer supplies no semantic end-of-turn prediction or word
alignment, and a quiet interval cannot establish a person's intent with
certainty. The acknowledgement vocabulary handles only a small set of cases.

There are also physical limits. Audio already rendered cannot be recalled, and
recognition backlog postpones a safe response. Faster model execution helps,
but it does not remove the need to distinguish captured input, available
observations, private intentions, and confirmed output.

Those distinctions define the architecture: continuous listening preserves the
input, private drafting preserves flexibility, controlled phrase commitment
preserves the timing decision, and conservative playback history preserves an
honest basis for the next answer.

*Related reading: [How we built Duo](https://duplexio.ai/blog/how-we-built-duo/).
Its problem-to-architecture presentation informed this article's organization;
the mechanisms above describe a frozen specialist cascade with deterministic
coordination.*
