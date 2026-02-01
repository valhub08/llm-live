#!/usr/bin/env python3
"""
Deepgram STT + OpenAI Translation
정확도 개선 버전
"""
import os
import asyncio
import json
from dotenv import load_dotenv
import websockets
from openai import AsyncOpenAI
import pyaudio

load_dotenv()


async def main():
    # API 키
    deepgram_key = os.getenv("DEEPGRAM_API_KEY")
    openai_key = os.getenv("OPENAI_API_KEY")

    if not deepgram_key or not openai_key:
        print("❌ API 키를 .env 파일에서 찾을 수 없습니다")
        return

    print("🔌 Deepgram + OpenAI 연결 중 (정확도 개선 버전)...\n")

    # OpenAI 클라이언트
    openai_client = AsyncOpenAI(api_key=openai_key)

    # 번역 함수 (GPT-4o 사용 - 더 정확)
    async def translate(text):
        try:
            response = await openai_client.chat.completions.create(
                model="gpt-4o",  # 더 정확한 모델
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
                temperature=0.2,  # 더 낮춰서 일관성 향상
                max_tokens=400
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            print(f"번역 에러: {e}")
            return ""

    # Deepgram WebSocket URL (개선된 파라미터)
    url = "wss://api.deepgram.com/v1/listen"
    params = {
        "language": "ko-KR",
        "model": "nova-2",
        "smart_format": "true",
        "punctuate": "true",
        "diarize": "false",
        "encoding": "linear16",
        "sample_rate": "16000",
    }

    # URL에 파라미터 추가
    param_str = "&".join([f"{k}={v}" for k, v in params.items()])
    full_url = f"{url}?{param_str}"

    # Headers
    headers = {
        "Authorization": f"Token {deepgram_key}",
    }

    try:
        async with websockets.connect(full_url, additional_headers=headers) as ws:
            print("✅ Deepgram 연결 성공!")
            print("🎤 한국어로 말하세요 (Ctrl+C로 종료)")
            print("💡 천천히 또렷하게 말하면 더 정확합니다\n")

            # 오디오 스트림 설정
            CHUNK = 8192  # 더 큰 청크 (안정성)
            FORMAT = pyaudio.paInt16
            CHANNELS = 1
            RATE = 16000

            p = pyaudio.PyAudio()
            stream = p.open(
                format=FORMAT,
                channels=CHANNELS,
                rate=RATE,
                input=True,
                frames_per_buffer=CHUNK
            )

            # 오디오 전송 태스크
            async def send_audio():
                try:
                    while True:
                        data = stream.read(CHUNK, exception_on_overflow=False)
                        await ws.send(data)
                        await asyncio.sleep(0.01)
                except Exception as e:
                    print(f"오디오 전송 에러: {e}")

            # 응답 수신 태스크
            async def receive_transcripts():
                try:
                    async for message in ws:
                        try:
                            data = json.loads(message)

                            # transcript 추출
                            if "channel" in data:
                                alternatives = data["channel"].get("alternatives", [])
                                if alternatives:
                                    transcript = alternatives[0].get("transcript", "")
                                    is_final = data.get("is_final", False)

                                    # 최종 결과만 처리
                                    if is_final and transcript.strip():
                                        print(f"{transcript}")

                                        # 번역
                                        translation = await translate(transcript)
                                        if translation:
                                            print(f"{translation}")
                                            print("==\n")

                        except json.JSONDecodeError:
                            pass
                        except Exception as e:
                            print(f"메시지 처리 에러: {e}")

                except Exception as e:
                    print(f"수신 에러: {e}")

            # 두 태스크 동시 실행
            await asyncio.gather(
                send_audio(),
                receive_transcripts()
            )

    except KeyboardInterrupt:
        print("\n\n⏹️ 종료됨")
    except Exception as e:
        print(f"❌ 에러: {e}")
        import traceback
        traceback.print_exc()
    finally:
        if 'stream' in locals():
            stream.stop_stream()
            stream.close()
        if 'p' in locals():
            p.terminate()


if __name__ == "__main__":
    asyncio.run(main())
