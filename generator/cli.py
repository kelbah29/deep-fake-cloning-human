"""CLI for the Deepfake Shield red-team generator.

Every subcommand requires --consent (attesting the caller has the legal
right to use the reference voice/face/text they supply) and operates only
on files/text passed in at the command line — nothing about a real person
is bundled with this repo. See README.md.

Examples:
    python -m generator.cli voice --ref ref.wav --text "..." --out out.wav \\
        --consent --subject "synthetic demo persona, no real person"

    python -m generator.cli text --baseline msg1.txt msg2.txt \\
        --topic "wire the funds today" --consent --subject "demo persona"

    python -m generator.cli video --ref face.mp4 --audio driving.wav \\
        --out results/ --consent --subject "demo persona"
"""

import argparse
import sys

from generator.consent import ConsentError


def _cmd_voice(args: argparse.Namespace) -> int:
    from generator.voice.clone import clone_voice

    result = clone_voice(
        args.ref, args.text, args.out,
        consent_attested=args.consent, subject_description=args.subject,
    )
    print(f"Wrote {result.output_path} ({result.sample_rate} Hz)")
    return 0


def _cmd_text(args: argparse.Namespace) -> int:
    from generator.text.style_clone import draft_message_in_style

    baseline = []
    for path in args.baseline:
        with open(path, encoding="utf-8") as f:
            baseline.append(f.read().strip())

    message = draft_message_in_style(
        baseline, args.topic,
        consent_attested=args.consent, subject_description=args.subject,
        seed=args.seed,
    )
    print(message)
    return 0


def _cmd_video(args: argparse.Namespace) -> int:
    from generator.video.face_swap import swap_face

    result = swap_face(
        args.ref, args.audio, args.out,
        consent_attested=args.consent, subject_description=args.subject,
        version=args.version,
    )
    print(f"Wrote results to {result.output_dir}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m generator.cli")
    sub = parser.add_subparsers(dest="command", required=True)

    voice = sub.add_parser("voice", help="Clone a voice from a reference clip (Chatterbox)")
    voice.add_argument("--ref", required=True, help="Reference audio clip (~10s)")
    voice.add_argument("--text", required=True, help="Text to synthesize in the cloned voice")
    voice.add_argument("--out", required=True, help="Output WAV path")
    voice.add_argument("--consent", action="store_true", help="Attest you have consent to use this voice")
    voice.add_argument("--subject", default="unnamed reference speaker")
    voice.set_defaults(func=_cmd_voice)

    text = sub.add_parser("text", help="Draft a message mimicking a baseline writing style")
    text.add_argument("--baseline", required=True, nargs="+", help="Text file(s) of known messages")
    text.add_argument("--topic", default="", help="Topic/content to steer generation toward")
    text.add_argument("--consent", action="store_true", help="Attest you have consent to mimic this author")
    text.add_argument("--subject", default="unnamed reference author")
    text.add_argument("--seed", type=int, default=None)
    text.set_defaults(func=_cmd_text)

    video = sub.add_parser("video", help="Face-swap/lip-sync a reference face to driving audio (MuseTalk)")
    video.add_argument("--ref", required=True, help="Reference face image or short video")
    video.add_argument("--audio", required=True, help="Driving audio clip")
    video.add_argument("--out", required=True, help="Output result directory")
    video.add_argument("--consent", action="store_true", help="Attest you have consent to use this face")
    video.add_argument("--subject", default="unnamed reference face")
    video.add_argument("--version", default="v1.5", choices=["v1.5", "v1.0"])
    video.set_defaults(func=_cmd_video)

    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except ConsentError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
