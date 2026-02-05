#!/usr/bin/env python3
"""
오디오 파일 번역기 (MP3/WAV -> 한국어 인식 -> 영어 번역)
OpenAI Whisper (STT) + GPT-4o (Translation)
"""
import os
import sys
import asyncio
from dotenv import load_dotenv
from openai import AsyncOpenAI
from pydub import AudioSegment
import tempfile

load_dotenv()


class FileTranslator:
    def __init__(self):
        self.client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))

    async def transcribe_audio(self, audio_file_path):
        """Whisper API로 음성 인식"""
        try:
            with open(audio_file_path, "rb") as audio_file:
                transcript = await self.client.audio.transcriptions.create(
                    model="whisper-1",
                    file=audio_file,
                    language="ko"
                )
            return transcript.text
        except Exception as e:
            print(f"STT 에러: {e}")
            return ""

    async def translate_text(self, text):
        """GPT-4o로 번역"""
        try:
            response = await self.client.chat.completions.create(
                model="gpt-4o",
                messages=[
                    {
                        "role": "system",
                        "content": """You are a professional Korean-English translator.
Translate the Korean text to natural, accurate English.
- Preserve the meaning and tone
- Use natural English expressions
- Output ONLY the translation, no explanations"""
                    },
                    {
                        "role": "user",
                        "content": text
                    }
                ],
                temperature=0.2,
                max_tokens=2000
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            print(f"번역 에러: {e}")
            return ""

    def convert_to_wav(self, input_path):
        """MP3 등을 WAV로 변환 (Whisper API 호환)"""
        ext = os.path.splitext(input_path)[1].lower()

        if ext == ".wav":
            return input_path, False

        try:
            audio = AudioSegment.from_file(input_path)
            # Whisper에 맞게 16kHz mono로 변환
            audio = audio.set_frame_rate(16000).set_channels(1)

            temp_file = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
            temp_path = temp_file.name
            temp_file.close()

            audio.export(temp_path, format="wav")
            return temp_path, True
        except Exception as e:
            print(f"파일 변환 에러: {e}")
            print("pydub와 ffmpeg가 설치되어 있는지 확인하세요:")
            print("  pip install pydub")
            print("  brew install ffmpeg  (macOS)")
            return None, False

    def split_audio(self, audio_path, chunk_duration_ms=30000):
        """긴 오디오를 청크로 분할 (Whisper 제한 25MB)"""
        try:
            audio = AudioSegment.from_file(audio_path)
            chunks = []

            for i in range(0, len(audio), chunk_duration_ms):
                chunk = audio[i:i + chunk_duration_ms]
                temp_file = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
                temp_path = temp_file.name
                temp_file.close()
                chunk.export(temp_path, format="wav")
                chunks.append(temp_path)

            return chunks
        except Exception as e:
            print(f"오디오 분할 에러: {e}")
            return []

    async def process_file(self, file_path):
        """파일 처리 메인 함수"""
        if not os.path.exists(file_path):
            print(f"파일을 찾을 수 없습니다: {file_path}")
            return

        ext = os.path.splitext(file_path)[1].lower()
        if ext not in [".mp3", ".wav", ".m4a", ".ogg", ".flac", ".webm"]:
            print(f"지원하지 않는 형식입니다: {ext}")
            print("지원 형식: mp3, wav, m4a, ogg, flac, webm")
            return

        print(f"파일: {os.path.basename(file_path)}")
        print("=" * 50)
        print()

        # WAV로 변환
        wav_path, was_converted = self.convert_to_wav(file_path)
        if not wav_path:
            return

        try:
            # 파일 크기 확인 (25MB 제한)
            file_size = os.path.getsize(wav_path)

            if file_size > 24 * 1024 * 1024:  # 24MB 이상이면 분할
                chunks = self.split_audio(wav_path)
                all_text = []

                for i, chunk_path in enumerate(chunks):
                    korean_text = await self.transcribe_audio(chunk_path)
                    if korean_text.strip():
                        all_text.append(korean_text)
                    os.remove(chunk_path)

                korean_text = " ".join(all_text)
            else:
                korean_text = await self.transcribe_audio(wav_path)

            if korean_text.strip():
                print(korean_text)
                print()

                english_text = await self.translate_text(korean_text)

                if english_text:
                    print(english_text)
                    print()
                    print("=" * 50)
            else:
                print("음성을 인식하지 못했습니다.")

        finally:
            if was_converted and os.path.exists(wav_path):
                os.remove(wav_path)


async def main():
    if len(sys.argv) < 2:
        print("사용법: python file_translator.py <오디오파일>")
        print("예시: python file_translator.py audio.mp3")
        print("지원 형식: mp3, wav, m4a, ogg, flac, webm")
        return

    file_path = sys.argv[1]
    translator = FileTranslator()
    await translator.process_file(file_path)


if __name__ == "__main__":
    asyncio.run(main())
