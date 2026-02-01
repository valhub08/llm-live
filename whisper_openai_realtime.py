#!/usr/bin/env python3
"""
OpenAI Whisper (STT) + GPT-5.2 (Translation)
최신 GPT-5.2 모델 사용 (reasoning_effort=none, verbosity=low)
"""
import os
import asyncio
import pyaudio
import wave
from dotenv import load_dotenv
from openai import AsyncOpenAI
import numpy as np
import tempfile

load_dotenv()


class WhisperTranslator:
    def __init__(self):
        self.client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))

        # 오디오 설정
        self.CHUNK = 1024
        self.FORMAT = pyaudio.paInt16
        self.CHANNELS = 1
        self.RATE = 16000
        self.SILENCE_THRESHOLD = 800  # 음성 감지 임계값 (낮으면 배경소음에 반응)
        self.SILENCE_DURATION = 1.5  # 1.5초 침묵 = 문장 끝

        self.p = pyaudio.PyAudio()
        self.stream = None

    def get_audio_level(self, data):
        """오디오 볼륨 레벨 계산"""
        audio_data = np.frombuffer(data, dtype=np.int16)
        return np.abs(audio_data).mean()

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
        """GPT-5.2로 번역"""
        try:
            response = await self.client.chat.completions.create(
                model="gpt-5.2",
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
                reasoning_effort="none",  # GPT-5.2: 빠른 응답
                verbosity="low",  # 간결한 번역
                max_completion_tokens=400  # GPT-5.2는 max_completion_tokens 사용
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            print(f"번역 에러: {e}")
            return ""

    def save_audio_chunk(self, frames):
        """녹음된 오디오를 임시 파일로 저장"""
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp_file:
            temp_path = temp_file.name

            wf = wave.open(temp_path, 'wb')
            wf.setnchannels(self.CHANNELS)
            wf.setsampwidth(self.p.get_sample_size(self.FORMAT))
            wf.setframerate(self.RATE)
            wf.writeframes(b''.join(frames))
            wf.close()

            return temp_path

    async def process_audio_chunk(self, frames):
        """오디오 청크 처리 (STT → 번역)"""
        if not frames:
            return

        # 너무 짧은 오디오 무시 (0.5초 미만 = Whisper hallucination 방지)
        min_frames = int(0.5 * self.RATE / self.CHUNK)
        if len(frames) < min_frames:
            return

        # 실제 음성이 포함된 프레임 비율 확인
        voice_frames = sum(1 for f in frames if self.get_audio_level(f) > self.SILENCE_THRESHOLD)
        voice_ratio = voice_frames / len(frames)
        if voice_ratio < 0.1:
            return

        # 임시 파일로 저장
        temp_path = self.save_audio_chunk(frames)

        try:
            # Whisper STT
            korean_text = await self.transcribe_audio(temp_path)

            if korean_text.strip():
                print(f"{korean_text}")

                # GPT-5.2 번역
                english_text = await self.translate_text(korean_text)

                if english_text:
                    print(f"{english_text}")
                    print("==\n")

        finally:
            # 임시 파일 삭제
            if os.path.exists(temp_path):
                os.remove(temp_path)

    async def start_recording(self):
        """실시간 녹음 및 처리"""
        print("🔌 OpenAI Whisper + GPT-5.2 시작")
        print("🎤 한국어로 말하세요 (Ctrl+C로 종료)")
        print("💡 최신 GPT-5.2 모델 사용 (reasoning_effort=none, verbosity=low)")
        print("")

        self.stream = self.p.open(
            format=self.FORMAT,
            channels=self.CHANNELS,
            rate=self.RATE,
            input=True,
            frames_per_buffer=self.CHUNK
        )

        frames = []
        silent_chunks = 0
        max_silent_chunks = int(self.SILENCE_DURATION * self.RATE / self.CHUNK)
        is_speaking = False

        try:
            while True:
                data = self.stream.read(self.CHUNK, exception_on_overflow=False)
                audio_level = self.get_audio_level(data)

                # 음성 감지
                if audio_level > self.SILENCE_THRESHOLD:
                    if not is_speaking:
                        is_speaking = True
                        print(f"\n🎙️ 녹음 시작 (레벨: {audio_level:.1f})", end="", flush=True)

                    frames.append(data)
                    silent_chunks = 0

                # 침묵 감지
                elif is_speaking:
                    frames.append(data)
                    silent_chunks += 1

                    # 충분한 침묵 = 문장 끝
                    if silent_chunks >= max_silent_chunks:
                        print(" ✓")

                        # 처리
                        await self.process_audio_chunk(frames)

                        # 초기화
                        frames = []
                        silent_chunks = 0
                        is_speaking = False

                await asyncio.sleep(0.01)

        except KeyboardInterrupt:
            print("\n\n⏹️ 종료됨")

        finally:
            if self.stream:
                self.stream.stop_stream()
                self.stream.close()
            self.p.terminate()


async def main():
    translator = WhisperTranslator()
    await translator.start_recording()


if __name__ == "__main__":
    asyncio.run(main())
