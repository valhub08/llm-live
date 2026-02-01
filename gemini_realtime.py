#!/usr/bin/env python3
"""
Google Gemini 2.0 Flash - Live Audio Translation
Gemini Native Audio Streaming (STT + Translation in one step)
"""
import os
import asyncio
import pyaudio
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()


class GeminiLiveTranslator:
    def __init__(self):
        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise ValueError("GOOGLE_API_KEY not found in .env")

        self.client = genai.Client(api_key=api_key)
        self.model_id = "gemini-2.0-flash-exp"

        # Audio settings
        self.CHUNK = 1024
        self.FORMAT = pyaudio.paInt16
        self.CHANNELS = 1
        self.RATE = 16000

        self.p = pyaudio.PyAudio()
        self.stream = None

    def get_system_prompt(self):
        return """You are a real-time translator. Listen to Korean audio and provide translations.

IMPORTANT OUTPUT FORMAT:
- First line: Original Korean text (transcription)
- Second line: English translation
- NO other text, explanations, or formatting
- NO prefixes like "Original:", "Translation:", etc.
- Just two clean lines of text

Example:
안녕하세요
Hello

Wait for complete sentences before responding. Be accurate and natural."""

    def parse_response(self, response_text):
        """Parse response into source and translation"""
        lines = [line.strip() for line in response_text.strip().split('\n') if line.strip()]

        # Remove common prefixes
        prefixes = ['Translation:', 'Translated:', 'Output:', 'Original:', 'Source:']
        cleaned = []
        for line in lines:
            for prefix in prefixes:
                if line.startswith(prefix):
                    line = line[len(prefix):].strip()
            line = line.replace('**', '').replace('*', '')
            if line:
                cleaned.append(line)

        if len(cleaned) >= 2:
            return cleaned[0], cleaned[1]
        elif len(cleaned) == 1:
            return "", cleaned[0]
        return "", ""

    async def start(self):
        print("🔌 Google Gemini 2.0 Flash Live Translation")
        print("🎤 한국어로 말하세요 (Ctrl+C로 종료)")
        print("")

        self.stream = self.p.open(
            format=self.FORMAT,
            channels=self.CHANNELS,
            rate=self.RATE,
            input=True,
            frames_per_buffer=self.CHUNK
        )

        config = types.LiveConnectConfig(
            response_modalities=["TEXT"],
        )

        try:
            async with self.client.aio.live.connect(
                model=self.model_id,
                config=config
            ) as session:
                await session.send(self.get_system_prompt(), end_of_turn=True)

                async def send_audio():
                    try:
                        while True:
                            data = self.stream.read(self.CHUNK, exception_on_overflow=False)
                            await session.send(data, mime_type="audio/pcm")
                            await asyncio.sleep(0.01)
                    except Exception:
                        pass

                async def receive_responses():
                    turn_text = []
                    async for response in session.receive():
                        if response.text:
                            turn_text.append(response.text)

                        if response.server_content and response.server_content.turn_complete:
                            full_response = "".join(turn_text).strip()
                            if full_response:
                                source, translation = self.parse_response(full_response)
                                if source or translation:
                                    if source:
                                        print(f"{source}")
                                    if translation:
                                        print(f"{translation}")
                                    print("==\n")
                            turn_text = []

                await asyncio.gather(send_audio(), receive_responses())

        except KeyboardInterrupt:
            print("\n\n⏹️ 종료됨")
        finally:
            if self.stream:
                self.stream.stop_stream()
                self.stream.close()
            self.p.terminate()


async def main():
    translator = GeminiLiveTranslator()
    await translator.start()


if __name__ == "__main__":
    asyncio.run(main())
