"""
Telegram bot for speech‑to‑text transcription
============================================

This script implements a Telegram bot that listens for incoming voice
messages, audio files and video files and responds with a text
transcription of any speech it contains.  It uses the open source
Whisper model from OpenAI for speech recognition and a tiny helper
library to install and expose a local `ffmpeg` binary so that
audio can be extracted from video files.  Whisper can recognise
multiple languages, so the bot will automatically transcribe Arabic,
English and Turkish (and many other languages) without any extra
configuration.

**Prerequisites**
-----------------

The bot depends on a few Python packages that are not part of the
standard library:

* ``python‑telegram‑bot`` (version 20 or later) — the official
  asynchronous client for the Telegram Bot API.
* ``openai‑whisper`` — the open source implementation of OpenAI’s
  Whisper speech‑to‑text models.
* ``static‑ffmpeg`` — downloads a prebuilt ffmpeg binary and adds it
  to your ``PATH`` so that Whisper can extract audio from video
  containers.  Without this package Whisper cannot handle video
  messages.

You can install these dependencies using ``pip``:

.. code-block:: bash

    pip install --upgrade python-telegram-bot openai-whisper static-ffmpeg

If you plan to use a GPU for inference, make sure that your
``torch`` installation is built with CUDA support.  On a CPU‑only
machine the smaller models (``base`` or ``small``) work reasonably
well but may take several seconds per minute of audio.

**Configuration**
-----------------

The bot reads the Telegram API token from the environment variable
``TELEGRAM_BOT_TOKEN``.  To run the bot, set this variable to your
bot’s token and execute the script.  For example:

.. code-block:: bash

    export TELEGRAM_BOT_TOKEN=8042429025:AAG7f012htV1avfLvjxu4ILQXHYqcCUsWDs
    python telegram_bot.py

Alternatively, you can hard‑code the token by replacing the
``YOUR_TOKEN_HERE`` placeholder below, but for security reasons it is
recommended to use an environment variable.

**Usage**
---------

Once the bot is running, send it a voice message, an audio file or a
video.  The bot downloads the file, passes it through Whisper and
replies with the transcribed text.  Whisper automatically detects
the language of the speech and keeps the original language in the
transcription.  If no speech is detected, the bot replies with a
message indicating that nothing was recognised.

"""

import asyncio
import logging
import os
from pathlib import Path
from typing import Optional

from telegram import Update
from telegram.ext import (
    Application,
    ApplicationBuilder,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

# Attempt to import optional dependencies.  These imports are placed
# here so that the rest of the file can be parsed even if the
# libraries are not installed yet.  The bot will gracefully inform
# users if dependencies are missing.
try:
    import whisper  # type: ignore
except ImportError:  # pragma: no cover - installation runtime check
    whisper = None  # type: ignore

try:
    import static_ffmpeg  # type: ignore
except ImportError:  # pragma: no cover
    static_ffmpeg = None  # type: ignore


# Configure basic logging so that debugging information is printed to
# standard output.  Telegram’s internal logging is quite chatty; set
# the level to INFO or WARNING to reduce noise.
logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)


class SpeechToTextBot:
    """Encapsulates the Telegram bot and transcription logic.

    An instance of this class holds a Whisper model in memory and
    registers handlers with the Telegram ``Application`` to respond
    to incoming messages.  The handlers are asynchronous so as not
    to block the event loop while Whisper is running.
    """

    def __init__(self, token: str, model_name: str = "base") -> None:
        """Initialise the bot.

        Parameters
        ----------
        token:
            Your Telegram bot token.
        model_name:
            The name of the Whisper model to load.  Valid options
            include ``"tiny"``, ``"base"``, ``"small"``, ``"medium"``
            and ``"large"``.  Smaller models are faster but less
            accurate; larger models require significantly more memory.
        """

        self.token = token
        self.model_name = model_name

        # Attempt to set up ffmpeg if the helper library is available.
        if static_ffmpeg is not None:
            try:
                # This call downloads the platform‑specific ffmpeg
                # binary to a temporary directory and adds it to
                # os.environ['PATH'].  If ffmpeg is already on the
                # PATH this call is effectively a no‑op.
                static_ffmpeg.add_paths(weak=True)
            except Exception as exc:
                logger.warning(
                    "Could not add ffmpeg to PATH automatically: %s", exc
                )

        # Load the Whisper model.  If whisper is None this will
        # raise an AttributeError which is caught during startup.
        if whisper is None:
            raise ImportError(
                "The openai‑whisper package is not installed.\n"
                "Please install it with 'pip install openai-whisper' and ensure"
                " that ffmpeg is available."
            )
        logger.info("Loading Whisper model '%s'...", self.model_name)
        self.model = whisper.load_model(self.model_name)
        logger.info("Whisper model loaded successfully.")

    async def start(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Send a message when the /start command is issued."""
        await update.message.reply_text(
            "مرحبا!\n\n"
            "أرسل لي رسالة صوتية أو فيديو وسأعيد لك نص الكلام الذي قيل.\n"
            "يدعم البوت العربية والإنجليزية والتركية بشكل تلقائي."
        )

    async def help_command(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Send a help message."""
        await update.message.reply_text(
            "للاستخدام، أرسل ببساطة مقطع صوتي (Voice) أو فيديو، وسأقوم"
            " بتحويل الصوت إلى نص وإرساله لك مرة أخرى."
        )

    async def transcribe_file(self, file_path: Path) -> Optional[str]:
        """Run Whisper on the given file and return the transcribed text.

        Returns ``None`` if no speech is recognised or transcription fails.
        """

        try:
            # The model returns a dict with a 'text' field containing
            # the full transcript.  We explicitly set 'task' to
            # 'transcribe' so that Whisper returns the original
            # language rather than translating it to English.
            logger.info("Transcribing file %s", file_path)
            result = self.model.transcribe(
                str(file_path),
                task="transcribe",
                fp16=False,  # ensure compatibility on CPU
            )
            text = result.get("text", "").strip()
            if text:
                return text
            return None
        except Exception as exc:
            logger.error("Error transcribing %s: %s", file_path, exc)
            return None

    async def handle_voice(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Handle incoming voice messages and short audio clips."""
        voice = update.message.voice or update.message.audio
        if not voice:
            return

        # Download the voice note to a temporary file
        file = await context.bot.get_file(voice.file_id)
        tmp_dir = Path("/tmp/telegram_bot_downloads")
        tmp_dir.mkdir(parents=True, exist_ok=True)
        tmp_file = tmp_dir / f"{voice.file_unique_id}.ogg"
        await file.download_to_drive(str(tmp_file))

        # Transcribe and reply
        transcription = await self.transcribe_file(tmp_file)
        if transcription:
            await update.message.reply_text(transcription)
        else:
            await update.message.reply_text(
                "لم أستطع استخراج أي كلام من الصوت المرسل."
            )

        # Clean up the temporary file
        try:
            tmp_file.unlink()
        except OSError:
            pass

    async def handle_video(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Handle incoming video messages."""
        video = update.message.video
        if not video:
            return

        file = await context.bot.get_file(video.file_id)
        tmp_dir = Path("/tmp/telegram_bot_downloads")
        tmp_dir.mkdir(parents=True, exist_ok=True)
        tmp_file = tmp_dir / f"{video.file_unique_id}.mp4"
        await file.download_to_drive(str(tmp_file))

        transcription = await self.transcribe_file(tmp_file)
        if transcription:
            await update.message.reply_text(transcription)
        else:
            await update.message.reply_text(
                "لم أستطع استخراج أي كلام من الفيديو المرسل."
            )

        try:
            tmp_file.unlink()
        except OSError:
            pass

    async def handle_document(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Handle audio or video files sent as documents."""
        doc = update.message.document
        if not doc:
            return

        # We only process documents that are audio or video.  If the
        # mime type is unknown we still attempt to transcribe it, but
        # Whisper may not handle arbitrary files gracefully.
        if doc.mime_type and not doc.mime_type.startswith(("audio/", "video/")):
            await update.message.reply_text(
                "الملف المرسل ليس ملفاً صوتياً أو فيديو."
            )
            return

        file = await context.bot.get_file(doc.file_id)
        tmp_dir = Path("/tmp/telegram_bot_downloads")
        tmp_dir.mkdir(parents=True, exist_ok=True)
        # Use the original filename if available, otherwise unique ID
        filename = doc.file_name or f"{doc.file_unique_id}"
        tmp_file = tmp_dir / filename
        await file.download_to_drive(str(tmp_file))

        transcription = await self.transcribe_file(tmp_file)
        if transcription:
            await update.message.reply_text(transcription)
        else:
            await update.message.reply_text(
                "لم أستطع استخراج أي كلام من الملف المرسل."
            )

        try:
            tmp_file.unlink()
        except OSError:
            pass

    async def error_handler(self, update: object, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Handle errors raised by Telegram API calls."""
        logger.error("Exception while handling an update:", exc_info=context.error)
        # Inform the user that an error occurred
        if isinstance(update, Update) and update.effective_message:
            await update.effective_message.reply_text(
                "حدث خطأ غير متوقع. يرجى المحاولة مرة أخرى لاحقاً."
            )

    async def run(self) -> None:
        """Start the bot and run it until interrupted."""
        application: Application = (
            ApplicationBuilder().token(self.token).concurrent_updates(True).build()
        )

        # Register command handlers
        application.add_handler(CommandHandler("start", self.start))
        application.add_handler(CommandHandler("help", self.help_command))

        # Register message handlers
        application.add_handler(
            MessageHandler(filters.VOICE | filters.AUDIO, self.handle_voice)
        )
        application.add_handler(
            MessageHandler(filters.VIDEO, self.handle_video)
        )
        application.add_handler(
            MessageHandler(filters.Document.ALL, self.handle_document)
        )

        # Register a global error handler
        application.add_error_handler(self.error_handler)

        # Start the bot (this call blocks until the process receives
        # SIGINT or SIGTERM)
        logger.info("Bot is polling for updates...")
        await application.initialize()
        await application.start()
        try:
            await application.updater.start_polling()
            await asyncio.Event().wait()  # run forever
        finally:
            await application.stop()
            await application.shutdown()


def main() -> None:
    """Entrypoint for running the bot from the command line."""
    token = os.getenv("TELEGRAM_BOT_TOKEN") or "YOUR_TOKEN_HERE"
    if token == "YOUR_TOKEN_HERE":
        raise SystemExit(
            "Error: TELEGRAM_BOT_TOKEN environment variable not set."
            "\nPlease export TELEGRAM_BOT_TOKEN or edit the script to provide the token."
        )

    # Select the Whisper model name.  You can change this to 'tiny', 'small'
    # etc. to trade accuracy for speed and resource usage.
    model_name = os.getenv("WHISPER_MODEL", "base")

    bot = SpeechToTextBot(token, model_name=model_name)
    asyncio.run(bot.run())


if __name__ == "__main__":
    main()
