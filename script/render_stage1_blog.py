"""Render original Stage 1 blog diagrams and explanatory GIFs.

From the repository root, with Python 3.12 and an isolated rendering dependency:
    uv run --no-project --python 3.12 --with pillow==10.2.0 python script/render_stage1_blog.py

These drawings are conceptual illustrations, not captured runtime measurements.
The application does not depend on Pillow or import this script.
"""

import math
from html import escape
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "docs" / "assets" / "stage1"
W, H = 1280, 800
BG = "#101827"
PANEL = "#19263a"
INK = "#edf3fb"
MUTED = "#afbed2"
BLUE = "#83b9ff"
GREEN = "#6cddbb"
AMBER = "#ffd084"
RED = "#ff8e9c"
LINE = "#405570"


def font(size, bold=False):
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    for directory in (
        Path("/usr/share/fonts/truetype/dejavu"),
        Path("/usr/local/share/fonts"),
        Path("/Library/Fonts"),
    ):
        if (directory / name).is_file():
            return ImageFont.truetype(str(directory / name), size)
    try:
        return ImageFont.truetype(name, size)
    except OSError:
        return ImageFont.load_default(size=size)


def label(draw, xy, text, size=20, fill=INK, bold=False, max_width=None):
    max_width = W - 36 - xy[0] if max_width is None else max_width
    selected = font(size, bold)
    while draw.textlength(text, font=selected) > max_width and size > 14:
        size -= 1
        selected = font(size, bold)
    draw.text(xy, text, font=selected, fill=fill)


def card(draw, bounds, title, lines, color=BLUE):
    x, y, right, bottom = bounds
    draw.rounded_rectangle(bounds, radius=18, fill=PANEL, outline=LINE, width=2)
    draw.rounded_rectangle((x, y, x + 6, bottom), radius=3, fill=color)
    label(draw, (x + 22, y + 17), title, 23, color, True, max_width=right - x - 44)
    for i, text in enumerate(lines):
        label(draw, (x + 22, y + 57 + i * 29), text, 19, max_width=right - x - 44)


def arrow(draw, start, end, color=MUTED, width=3):
    draw.line((start, end), fill=color, width=width)
    angle = math.atan2(end[1] - start[1], end[0] - start[0])
    points = [
        end,
        (end[0] - 12 * math.cos(angle - 0.5), end[1] - 12 * math.sin(angle - 0.5)),
        (end[0] - 12 * math.cos(angle + 0.5), end[1] - 12 * math.sin(angle + 0.5)),
    ]
    draw.polygon(points, fill=color)


def base(title, subtitle):
    image = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(image)
    label(draw, (36, 25), "STAGE 1 / FROZEN SPECIALISTS + RULES", 17, GREEN, True)
    label(draw, (36, 58), title, 32, INK, True)
    label(draw, (36, 108), subtitle, 19, MUTED)
    label(
        draw,
        (36, 768),
        "Conceptual animation | phase lengths are illustrative | no audio",
        16,
        MUTED,
    )
    return image, draw


def save_animation(name, frames, durations, poster_index):
    palette = frames[0].quantize(colors=128).getpalette()
    # Preserve state colors that first appear in later animation phases.
    for index, color in enumerate((BG, PANEL, INK, MUTED, BLUE, GREEN, AMBER, RED, LINE)):
        offset = (119 + index) * 3
        palette[offset : offset + 3] = [int(color[i : i + 2], 16) for i in (1, 3, 5)]
    palette_image = Image.new("P", (1, 1))
    palette_image.putpalette(palette)
    indexed = [frame.quantize(palette=palette_image, dither=Image.Dither.NONE) for frame in frames]
    indexed[0].save(
        OUTPUT / f"{name}.gif",
        save_all=True,
        append_images=indexed[1:],
        duration=durations,
        loop=0,
        optimize=True,
        disposal=2,
    )
    frames[poster_index].save(OUTPUT / f"{name}-poster.png")


def duplex_animation():
    # Each phase is an explanatory snapshot. ASR capture continues in every phase.
    phases = [
        {
            "title": "1. Listen continuously",
            "user": "What is the capital of India?",
            "asr": ["Partial: What is the capital of", "Final word is still pending"],
            "draft": ["A private draft may start", "No speech commitment yet"],
            "output": ["Silent", "Microphone remains active"],
            "action": "DRAFT is reversible; EMIT still waits for the input tail.",
            "history": "Assistant history: empty",
            "gen": 1,
            "mode": "hold",
        },
        {
            "title": "2. Validate the input tail",
            "user": "The user stops speaking",
            "asr": ["Complete: ... capital of India?", "Progress covers the boundary"],
            "draft": ["Revise the earlier draft", "The capital of India is New Delhi."],
            "output": ["Silence rule + ASR gate pass", "Select a bounded phrase"],
            "action": "REVISE first; EMIT can follow once the current draft is ready.",
            "history": "Assistant history: empty",
            "gen": 2,
            "mode": "ready",
        },
        {
            "title": "3. Commit and stream audio",
            "user": "The microphone stays connected",
            "asr": ["Still processing captured audio", "Independent of speech output"],
            "draft": ["Commit: The capital of India", "is New Delhi."],
            "output": ["Pocket produces PCM chunks", "Output plays generation 2"],
            "action": "EMIT starts TTS. Queued speech has not yet become played history.",
            "history": "Assistant history: empty until a complete segment is confirmed",
            "gen": 2,
            "mode": "play",
        },
        {
            "title": "4. New voice triggers a fast pause",
            "user": "Sorry, I mean England.",
            "asr": ["New speech is being recognized", "Do not assume its words yet"],
            "draft": ["Current response is suspended", "Keep generation 2 for now"],
            "output": ["PAUSE stops queued playback", "Already rendered audio may finish"],
            "action": "Acoustic onset can pause before delayed ASR text arrives.",
            "history": "Partial segment: no guessed spoken words are added to dialogue",
            "gen": 2,
            "mode": "pause",
        },
        {
            "title": "5. Fresh correction replaces the response",
            "user": "Fresh ASR: Sorry, I mean England.",
            "asr": ["Input provenance is newer", "than the pause capture boundary"],
            "draft": ["YIELD + REVISE", "Build context for the new request"],
            "output": ["Flush old generation 2", "Reject its late unplayed PCM"],
            "action": "Increment generation; cancel old producers; retain valid played receipts.",
            "history": "Interrupted partial segment: structured metadata only",
            "gen": 3,
            "mode": "flush",
        },
        {
            "title": "6. Speak the updated answer",
            "user": "The correction is complete; the floor is quiet",
            "asr": ["Progress and word gates pass", "Capture still continues"],
            "draft": ["New request, fresh full cache", "The capital of England is London."],
            "output": ["Pocket streams generation 3", "Current PCM passes the boundary"],
            "action": "Only the replacement response is eligible for new playback.",
            "history": "The current segment still awaits its final played receipt",
            "gen": 3,
            "mode": "play",
        },
        {
            "title": "7. Confirm what actually played",
            "user": "Ready for another utterance",
            "asr": ["Always listening", "No capture stop/start at turn edges"],
            "draft": ["Generation finished", "No uncommitted text remains"],
            "output": ["Final played packet confirmed", "No queued or pending output"],
            "action": "Complete segment enters history; only then can the response complete.",
            "history": "Assistant history: The capital of England is London.",
            "gen": 3,
            "mode": "done",
        },
    ]
    frames, durations = [], []
    for index, phase in enumerate(phases):
        for sub in range(8):
            image, draw = base(
                "Listen, draft, speak, and handle a correction",
                "A possible rule-controlled path through Nemotron -> LFM3 -> Pocket TTS",
            )
            label(draw, (36, 155), phase["title"], 27, AMBER, True)
            label(draw, (1065, 159), f"gen {phase['gen']}", 24, GREEN, True)
            draw.rounded_rectangle((36, 207, 1244, 267), radius=12, fill=PANEL)
            label(draw, (54, 223), phase["user"], 23)
            label(draw, (36, 290), "CAPTURE / ASR IS ON", 18, GREEN, True)
            for packet in range(33):
                x = 300 + packet * 28 + sub * 3
                draw.rounded_rectangle((x, 290, x + 17, 309), radius=3, fill=GREEN)
            card(draw, (36, 340, 420, 482), "Nemotron / words + progress", phase["asr"])
            card(draw, (448, 340, 832, 482), "LFM3 / private draft", phase["draft"], AMBER)
            card(draw, (860, 340, 1244, 482), "Pocket / speech output", phase["output"], GREEN)
            arrow(draw, (422, 411), (446, 411))
            arrow(draw, (834, 411), (858, 411))
            label(draw, (36, 509), "PLAYBACK", 18, MUTED, True)
            for packet in range(12):
                x = 225 + packet * 58
                color = GREEN if phase["mode"] in {"play", "done"} else LINE
                if phase["mode"] == "pause":
                    color = AMBER
                if phase["mode"] == "flush":
                    color = RED
                draw.rounded_rectangle((x, 505, x + 40, 538), radius=5, fill=color)
                if phase["mode"] == "flush":
                    draw.line((x + 6, 512, x + 34, 531), fill=BG, width=3)
                if phase["mode"] == "play" and packet == sub:
                    draw.rectangle((x - 3, 502, x + 43, 541), outline=INK, width=2)
            modes = {
                "hold": "HELD",
                "ready": "READY",
                "play": "PLAYING",
                "pause": "PAUSED",
                "flush": "FLUSHED",
                "done": "CONFIRMED",
            }
            label(draw, (952, 508), modes[phase["mode"]], 20, AMBER, True)
            draw.rounded_rectangle((36, 568, 1244, 683), radius=16, fill=PANEL)
            label(draw, (54, 587), phase["action"], 21, INK)
            label(draw, (54, 627), phase["history"], 19, GREEN)
            for dot in range(len(phases)):
                x = 550 + dot * 28
                draw.ellipse((x, 718, x + 12, 730), fill=BLUE if dot == index else LINE)
            frames.append(image)
            durations.append(210 if sub < 7 else 650)
    save_animation("duplex-walkthrough", frames, durations, 32)


def receipt_animation():
    phases = [
        ("1. Transmit packet A", 1, 0, False, "A occupies a playback slot; history stays empty."),
        (
            "2. The audio renderer consumes A",
            1,
            0,
            False,
            "The device output path can still be ahead of the speaker.",
        ),
        (
            "3. Validate the consumed receipt",
            0,
            1,
            False,
            "Return the queue credit now; keep A pending confirmation.",
        ),
        (
            "4. Refill the released slot",
            1,
            1,
            False,
            "Packet B can flow while A awaits output confirmation.",
        ),
        (
            "5. Confirm A at the output time",
            1,
            0,
            False,
            "A was not the segment's final packet; no text is committed yet.",
        ),
        (
            "6. Confirm the segment's final packet",
            0,
            0,
            True,
            "The whole segment is confirmed; add its text to history.",
        ),
    ]
    frames, durations = [], []
    for index, (title, queued, pending, complete, explanation) in enumerate(phases):
        image, draw = base(
            "One audio packet, two different receipts",
            "Consumed releases credit; played confirms output for conversation history",
        )
        label(draw, (36, 159), title, 27, AMBER, True)
        card(
            draw,
            (36, 230, 396, 380),
            "Playback coordinator",
            ["Bounded audio buffers", "Checks generation + sequence"],
        )
        card(
            draw,
            (460, 230, 820, 380),
            "Audio renderer",
            ["Feeds samples to the device path", "Reports consumed audio"],
            GREEN,
        )
        card(
            draw,
            (884, 230, 1244, 380),
            "Device output",
            ["Output timestamp / latency", "Used for the played receipt"],
            AMBER,
        )
        arrow(draw, (400, 290), (456, 290))
        arrow(draw, (824, 290), (880, 290))
        if index >= 2:
            arrow(draw, (640, 388), (640, 422), GREEN)
            arrow(draw, (640, 422), (220, 422), GREEN)
            label(draw, (280, 393), "consumed -> credit", 20, GREEN, True)
        if index >= 4:
            arrow(draw, (1060, 388), (1060, 465), AMBER)
            arrow(draw, (1060, 465), (220, 465), AMBER)
            label(draw, (720, 436), "played -> confirmation", 20, AMBER, True)
        card(
            draw,
            (36, 503, 396, 630),
            f"Queued packets: {queued}",
            ["Illustrative packet accounting"],
            BLUE,
        )
        card(
            draw,
            (460, 503, 820, 630),
            f"Awaiting confirmation: {pending}",
            ["Separate from queue credits"],
            AMBER,
        )
        card(
            draw,
            (884, 503, 1244, 630),
            "Played history",
            ["London." if complete else "(no complete segment yet)"],
            GREEN,
        )
        label(draw, (36, 664), explanation, 22)
        label(
            draw,
            (36, 708),
            "The response stays active while any output confirmation is outstanding.",
            20,
            MUTED,
        )
        frames.append(image)
        durations.append(2200)
    save_animation("playback-receipts", frames, durations, 3)


def svg_document(width, height, title):
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-labelledby="title">',
        f'<title id="title">{escape(title)}</title>',
        '<defs><marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" '
        'markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
        f'<path d="M 0 0 L 10 5 L 0 10 z" fill="{MUTED}"/></marker></defs>',
        f'<rect width="{width}" height="{height}" rx="20" fill="{BG}"/>',
        '<g font-family="DejaVu Sans,Arial,sans-serif">',
    ]


def svg_text(parts, x, y, text, size=20, color=INK, bold=False):
    weight = ' font-weight="700"' if bold else ""
    parts.append(
        f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}"{weight}>{escape(text)}</text>'
    )


def svg_box(parts, x, y, w, h, title, lines, color=BLUE):
    parts.append(
        f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="16" '
        f'fill="{PANEL}" stroke="{LINE}" stroke-width="2"/>'
    )
    svg_text(parts, x + 20, y + 34, title, 23, color, True)
    for i, line in enumerate(lines):
        svg_text(parts, x + 20, y + 69 + i * 28, line, 18)


def svg_arrow(parts, points):
    parts.append(
        f'<polyline points="{points}" fill="none" stroke="{MUTED}" '
        'stroke-width="3" marker-end="url(#arrow)"/>'
    )


def write_svg(name, parts):
    parts.extend(["</g>", "</svg>"])
    (OUTPUT / name).write_text("\n".join(parts) + "\n")


def architecture():
    parts = svg_document(1400, 1090, "Full-duplex cascade and its rule coordination path")
    svg_text(parts, 36, 42, "FULL DUPLEX / FROZEN SPECIALISTS + RULES", 18, GREEN, True)
    svg_text(
        parts, 36, 87, "Continuous input, private preparation, controlled speech", 33, INK, True
    )
    svg_text(
        parts,
        36,
        124,
        "Content flows forward; observations and rules control its timing.",
        20,
        MUTED,
    )
    svg_box(
        parts,
        36,
        172,
        1328,
        130,
        "Always-on audio input",
        [
            "Capture continues during response preparation, speech output, and interruption.",
            "Persistent resampling and overlapping feature windows preserve a continuous stream.",
        ],
        GREEN,
    )
    svg_box(
        parts,
        36,
        370,
        385,
        176,
        "Nemotron / recognition",
        [
            "Incremental complete words",
            "Observed processing progress",
            "Cached encoder + recurrent decoder",
            "No semantic VAD or word alignment",
        ],
    )
    svg_box(
        parts,
        503,
        370,
        385,
        176,
        "Conversation coordinator",
        [
            "Transcript + draft + output state",
            "Rules decide when to act",
            "Separate drafting from emission",
            "One owner of conversation state",
        ],
        AMBER,
    )
    svg_box(
        parts,
        970,
        370,
        394,
        176,
        "Acoustic activity",
        [
            "Fast observations from audio energy",
            "New activity can trigger a pause",
            "A reason to wait for fresh words",
            "Activity alone does not explain intent",
        ],
        GREEN,
    )
    svg_arrow(parts, "228,304 228,366")
    svg_arrow(parts, "1167,304 1167,366")
    svg_arrow(parts, "423,456 499,456")
    svg_arrow(parts, "968,456 892,456")
    svg_box(
        parts,
        36,
        660,
        385,
        176,
        "LFM3 / private drafting",
        [
            "Available words + played history",
            "Private, bounded response draft",
            "Fresh complete state on revision",
            "Internal reasoning stays private",
        ],
        AMBER,
    )
    svg_box(
        parts,
        503,
        660,
        385,
        176,
        "Phrase commitment + Pocket",
        [
            "Gate on quiet floor + ASR readiness",
            "Commit a complete bounded phrase",
            "Synthesize only committed text",
            "Stream audio chunks progressively",
        ],
        GREEN,
    )
    svg_box(
        parts,
        970,
        660,
        394,
        176,
        "Speech output",
        [
            "Small, bounded audio queue",
            "Priority pause / resume / flush",
            "Reject obsolete response audio",
            "Confirm what reached the output",
        ],
        GREEN,
    )
    svg_arrow(parts, "570,548 570,594 228,594 228,656")
    svg_text(parts, 250, 625, "draft / revise", 18, AMBER)
    svg_arrow(parts, "695,548 695,656")
    svg_text(parts, 716, 609, "wait / emit", 18, AMBER)
    svg_arrow(parts, "820,548 820,579 1167,579 1167,656")
    svg_text(parts, 985, 622, "output controls", 18, AMBER)
    svg_arrow(parts, "423,747 499,747")
    svg_text(parts, 432, 723, "text", 16, MUTED)
    svg_arrow(parts, "890,747 966,747")
    svg_text(parts, 902, 723, "audio", 16, MUTED)
    svg_box(
        parts,
        36,
        926,
        1328,
        110,
        "Confirmed conversation memory",
        [
            "Complete confirmed speech enters dialogue; partial interruptions remain metadata.",
            "Valid played history and new user words inform the next response.",
        ],
        GREEN,
    )
    svg_arrow(parts, "1167,838 1167,922")
    svg_text(parts, 1190, 882, "receipts", 18, MUTED)
    svg_text(
        parts,
        36,
        1065,
        "Conceptual architecture. Arrows show responsibilities, not latency measurements.",
        18,
        MUTED,
    )
    write_svg("architecture.svg", parts)


def parallel_streams():
    parts = svg_document(1600, 775, "Overlapping input, recognition, preparation, and output")
    svg_text(parts, 36, 42, "FULL DUPLEX / ONE CONVERSATION, PARALLEL STREAMS", 18, GREEN, True)
    svg_text(
        parts,
        36,
        89,
        "Listen continuously; prepare early; interrupt obsolete speech",
        32,
        INK,
        True,
    )
    svg_text(
        parts,
        36,
        129,
        "Recognition follows captured audio. A pause can precede recognized correction words.",
        20,
        MUTED,
    )
    lanes = [
        ("User audio", 210),
        ("Recognized words", 310),
        ("Private draft", 410),
        ("Spoken output", 510),
        ("Coordination", 610),
    ]
    for title, y in lanes:
        svg_text(parts, 36, y + 27, title, 20, INK, True)
        parts.append(f'<rect x="260" y="{y}" width="1304" height="50" rx="10" fill="{PANEL}"/>')
    blocks = [
        (280, 210, 430, "What is the capital of India?", BLUE),
        (925, 210, 270, "Sorry, I mean England.", BLUE),
        (365, 310, 420, "... capital of India?", BLUE),
        (1020, 310, 270, "... I mean England.", BLUE),
        (470, 410, 350, "prepare / revise answer", AMBER),
        (1295, 410, 255, "replacement answer", AMBER),
        (810, 510, 115, "India...", GREEN),
        (1420, 510, 130, "London.", GREEN),
        (710, 610, 95, "gate", AMBER),
        (910, 610, 130, "PAUSE", RED),
        (1295, 610, 125, "REVISE", AMBER),
    ]
    for x, y, width, title, color in blocks:
        parts.append(f'<rect x="{x}" y="{y}" width="{width}" height="50" rx="8" fill="{color}"/>')
        svg_text(parts, x + 12, y + 32, title, 19, BG, True)
    # The first spoken block ends at onset: an output packet may still be in flight.
    parts.append(
        f'<line x1="925" y1="188" x2="925" y2="675" stroke="{RED}" '
        'stroke-width="2" stroke-dasharray="6 6"/>'
    )
    svg_text(parts, 951, 694, "new voice: pause now, interpret when words arrive", 18, RED)
    svg_arrow(parts, "260,731 1560,731")
    svg_text(parts, 36, 750, "Time", 20, MUTED)
    svg_text(
        parts,
        470,
        766,
        "Illustrative ordering and durations; no model latency is implied.",
        16,
        MUTED,
    )
    write_svg("parallel-streams.svg", parts)


def speech_lifecycle():
    parts = svg_document(1400, 838, "Draft, committed, and played are separate speech states")
    svg_text(parts, 36, 43, "STAGE 1 / THE SPEECH LIFECYCLE", 18, GREEN, True)
    svg_text(parts, 36, 91, "Generated words become history only after playback", 34, INK, True)
    svg_box(
        parts,
        36,
        154,
        395,
        185,
        "1 / DRAFT",
        [
            "Private text from the LLM",
            "Can be revised or discarded",
            "Bounded by text / worker limits",
            "May start before the user finishes",
        ],
        AMBER,
    )
    svg_box(
        parts,
        503,
        154,
        395,
        185,
        "2 / COMMITTED",
        [
            "A phrase is submitted to Pocket",
            "Has generation + segment IDs",
            "PCM can still be paused / flushed",
            "Submission is not a played receipt",
        ],
        BLUE,
    )
    svg_box(
        parts,
        970,
        154,
        394,
        185,
        "3 / PLAYED",
        [
            "Final segment packet confirmed",
            "Whole segment text enters history",
            "Feeds a future LLM request",
            "Late receipts keep their ordering",
        ],
        GREEN,
    )
    svg_arrow(parts, "433,240 499,240")
    svg_arrow(parts, "900,240 966,240")
    svg_text(parts, 437, 219, "EMIT", 16, MUTED)
    svg_text(parts, 901, 219, "ACK", 16, MUTED)
    svg_box(
        parts,
        36,
        403,
        628,
        155,
        "A correction invalidates unplayed work",
        [
            "Increment generation; cancel LLM and TTS; flush output.",
            "Old PCM cannot pass the current playback boundary.",
            "ASR keeps listening across the entire transition.",
        ],
        RED,
    )
    svg_box(
        parts,
        708,
        403,
        656,
        155,
        "Keep partial speech explicitly uncertain",
        [
            "A partly heard segment has structured interruption metadata.",
            "Never infer its spoken words from elapsed audio duration.",
            "Interrupted metadata is excluded from model dialogue.",
        ],
        AMBER,
    )
    svg_box(
        parts,
        36,
        622,
        1328,
        138,
        "Buffer capacity and played confirmation are separate",
        [
            "consumed: return playback credit, move samples into the awaiting-confirmation count.",
            "played: clear that count; only a final packet can confirm the complete segment.",
            "Completion waits for generation, synthesis, draft, queued audio, and confirmation.",
        ],
        GREEN,
    )
    svg_text(
        parts,
        36,
        803,
        "Conceptual illustration. Output timing estimates do not measure physical sound.",
        18,
        MUTED,
    )
    write_svg("speech-lifecycle.svg", parts)


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    architecture()
    parallel_streams()
    speech_lifecycle()
    duplex_animation()
    receipt_animation()
    for path in sorted(OUTPUT.iterdir()):
        print(f"{path.relative_to(ROOT)}: {path.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
