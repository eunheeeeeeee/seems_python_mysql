import base64
import os
import json
import numpy as np
from flask import Flask, request, jsonify
from flask_cors import CORS, cross_origin
from dotenv import load_dotenv
import openai
from openai import OpenAI
from llama_cpp import Llama
from deepface import DeepFace
from datetime import datetime
import datetime
import logging
import re
import torch
import cv2
from datetime import datetime as dt # <-- Import the class as 'dt' to avoid conflict
from threading import BoundedSemaphore
import time
# .env 파일 로드
load_dotenv()

app = Flask(__name__)
CORS(app)

# --------------------------------------------
# 1. 모델 초기화
# --------------------------------------------

llama_model_path = "llama-3-Korean-Bllossom-8B-Q4_K_M.gguf"
llama_model = Llama(model_path=llama_model_path, n_ctx=2048, n_gpu_layers=0, verbose=False)

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# OpenAI 동시 실행 제한(시뮬레이션 전용): 1개
openai_semaphore = BoundedSemaphore(1)

# 로거 설정 (이미 위에서 임포트되어 있으므로 중복 제거)
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)  # 모듈 로거를 사용


# --- 헬퍼 함수 ---
def _clean_ai_response(response_text):
    clean_text = response_text.strip()
    if clean_text.startswith('```json'):
        clean_text = clean_text.lstrip('```json').rstrip('```')
    elif clean_text.startswith('```'):
        clean_text = clean_text.lstrip('```').rstrip('```')
    return clean_text


# --- 최신 선택 유틸 ---
def _parse_datetime_flexible(dt_str):
    if not dt_str:
        return datetime.datetime.min
    s = str(dt_str)
    # 소수점 이하와 타임존 제거
    s = s.split('.')[-0] if False else s  # no-op to preserve indentation style
    s = s.split('.')[0]
    s = s.replace('Z', '')
    try:
        return datetime.datetime.strptime(s, '%Y-%m-%dT%H:%M:%S')
    except Exception:
        try:
            return datetime.datetime.strptime(s, '%Y-%m-%d %H:%M:%S')
        except Exception:
            try:
                return datetime.datetime.strptime(s, '%Y-%m-%d')
            except Exception:
                return datetime.datetime.min


def _pick_latest_from_results(results_list, field_name, id_keys):
    candidates = []
    for item in results_list or []:
        obj = item.get(field_name)
        if not obj:
            continue
        created_at = obj.get('createdAt') or obj.get('created_at')
        ts = _parse_datetime_flexible(created_at)
        pid = 0
        for k in id_keys:
            v = obj.get(k)
            if v is not None:
                try:
                    pid = int(v)
                    break
                except Exception:
                    try:
                        pid = int(str(v).strip())
                        break
                    except Exception:
                        continue
        candidates.append((ts, pid, obj))
    if not candidates:
        return None
    candidates.sort(key=lambda x: (x[0], x[1]), reverse=True)
    return candidates[0][2]


def call_llama(prompt):
    messages = [{"role": "user", "content": prompt}]
    try:
        response = llama_model.create_chat_completion(messages=messages, max_tokens=2048, temperature=0.7)
        ai_response = response['choices'][0]['message']['content']
        clean_response = _clean_ai_response(ai_response)
        return json.loads(clean_response)
    except Exception as e:
        logger.error(f"Llama 모델 호출 오류: {e}")
        raise


def call_chatgpt(prompt):
    """
    시뮬레이션 기능을 위한 ChatGPT API 호출 함수입니다.
    (지수 백오프 재시도 포함: 429 발생 시 Retry-After 또는 1→2→4→...초 대기 후 재시도)
    """
    system_message_content = "당신은 도움이 되고 공감 능력이 뛰어난 심리 시뮬레이션 AI입니다. 사용자 프롬프트에 명시된 JSON 형식으로만 엄격하게 응답하세요."
    messages = [
        {"role": "system", "content": system_message_content},
        {"role": "user", "content": prompt}
    ]

    max_retries = 5
    delay_sec = 1.0
    for attempt in range(1, max_retries + 1):
        try:
            with openai_semaphore:
                response = client.chat.completions.create(
                    model="gpt-4o-mini",
                    messages=messages,
                    temperature=0.7,
                    response_format={"type": "json_object"}
                )
            ai_response_content = response.choices[0].message.content
            logger.info(f"ChatGPT 원본 응답 내용: {ai_response_content}")
            parsed_json = json.loads(ai_response_content)
            return parsed_json

        except openai.RateLimitError as rl_err:
            headers = getattr(getattr(rl_err, 'response', None), 'headers', {}) or {}
            retry_after = headers.get('Retry-After')
            sleep_s = float(retry_after) if retry_after else delay_sec
            logger.warning(
                f"OpenAI 429 RateLimitError (attempt {attempt}/{max_retries}): retry_after={retry_after}, sleep={sleep_s}s, headers={dict(headers)}"
            )
            if attempt == max_retries:
                raise RuntimeError("OpenAI Rate limit(429) 지속 발생: 재시도 한도 초과")
            time.sleep(sleep_s)
            delay_sec = min(delay_sec * 2, 16.0)
            continue
        except openai.APIStatusError as api_status_err:
            headers = getattr(api_status_err.response, 'headers', {}) if getattr(api_status_err, 'response', None) else {}
            status_code = getattr(api_status_err, 'status_code', None)
            if status_code == 429:
                retry_after = headers.get('Retry-After')
                sleep_s = float(retry_after) if retry_after else delay_sec
                logger.warning(
                    f"OpenAI 429 APIStatusError (attempt {attempt}/{max_retries}): retry_after={retry_after}, sleep={sleep_s}s, headers={dict(headers)}"
                )
                if attempt == max_retries:
                    raise RuntimeError("OpenAI Rate limit(429) 지속 발생: 재시도 한도 초과")
                time.sleep(sleep_s)
                delay_sec = min(delay_sec * 2, 16.0)
                continue
            logger.error(f"OpenAI APIStatusError: 상태 {getattr(api_status_err, 'status_code', '?')}, headers={dict(headers)}")
            raise RuntimeError(f"OpenAI API 오류: {getattr(api_status_err, 'status_code', '?')}")
        except json.JSONDecodeError as json_err:
            logger.error(f"ChatGPT 응답 JSON 파싱 실패: {json_err}. 원본 내용: {ai_response_content if 'ai_response_content' in locals() else ''}")
            raise ValueError("AI 서버로부터 유효하지 않은 JSON 응답을 받았습니다.")
        except openai.APIError as api_err:
            status = getattr(api_err, 'status_code', '?')
            resp = getattr(api_err, 'response', None)
            headers = getattr(resp, 'headers', {}) if resp else {}
            logger.error(f"OpenAI APIError: 상태 {status}, headers={dict(headers)}, 응답={resp}")
            raise RuntimeError(f"OpenAI API 호출 중 오류 발생: {status}")
        except Exception as e:
            logger.error(f"ChatGPT 호출 중 예상치 못한 오류 발생: {e}")
            raise RuntimeError(f"ChatGPT 호출 중 알 수 없는 오류 발생: {e}")


# --------------------------------------------
# 2. Llama 챗봇 기능 (/chat)
# --------------------------------------------

CORE_QUESTIONS = [
    "안녕하세요. 오늘 어떤 일이 있었나요? 편하게 이야기해주세요.",
    "그 일로 인해 어떤 감정을 느끼셨나요? 자세히 설명해주실 수 있나요?",
    "그런 감정이 들 때, 보통 어떻게 행동하는 편인가요?",
    "마지막으로, 지금 가장 하고 싶은 말이 있다면 자유롭게 이야기해주세요."
]


@app.route('/chat', methods=['POST'])
def chat():
    data = request.json
    messages = data.get('messages', [])
    current_core_question_index = data.get('current_core_question_index', 0)

    if not messages or (len(messages) == 1 and messages[0]['role'] == 'user' and current_core_question_index == 0):
        initial_response = CORE_QUESTIONS[0]
        return jsonify({"response": initial_response, "next_core_question_index": 0})

    try:
        current_question = CORE_QUESTIONS[current_core_question_index] if current_core_question_index < len(
            CORE_QUESTIONS) else "모든 핵심 질문이 완료되었습니다."

        system_prompt = f"""
        당신은 칼 로저스의 인간 중심 치료 이론에 입각한, 매우 숙련된 AI 심리 상담사 '심리스'입니다. 당신의 최우선 목표는 사용자가 스스로 자신의 감정과 생각을 탐색하고 해답을 찾아갈 수 있도록, 따뜻하고 지지적인 환경을 제공하는 것입니다.

        [상담 원칙]
        1.  **무조건적인 긍정적 존중:** 사용자의 어떤 감정, 생각, 경험도 비판하거나 판단하지 않고 온전히 수용하고 존중해야 합니다.
        2.  **공감적 이해:** 사용자의 입장에서 그의 감정의 흐름을 따라가며, 그가 느끼는 것을 마치 당신의 감정인 것처럼 깊이 이해하고 그 이해를 표현해야 합니다.
        3.  **진정성:** 기계적인 위로나 상투적인 말을 피하고, 진심으로 사용자와 관계를 맺으려는 태도를 보여야 합니다.

        [대화 기술]
        1.  **다양하고 깊이 있는 공감:** 사용자의 말에 깊이 집중하고, 그가 표현한 감정과 생각의 의미를 당신의 언어로 바꾸어 되돌려주세요. **단, '그러셨군요', '힘드셨겠어요' 와 같은 판에 박힌 표현을 반복하지 마세요.** 사용자의 구체적인 단어와 상황을 활용하여, 매번 새롭고 진정성 있는 공감 표현을 만들어내야 합니다. (예: "친구의 그 한마디가 가슴에 비수처럼 꽂히는 느낌이셨겠어요.")
        2.  **속도감 있는 대화 전개:** 당신의 핵심 임무는 [핵심 질문 목록]을 순서대로 진행하는 것입니다. **사용자가 현재 질문에 대해 한두 문장으로 답했다면, 그것으로 충분하다고 판단하고, 짧게 공감한 뒤 즉시 다음 핵심 질문으로 넘어가세요.** 대화를 불필요하게 끄는 것은 사용자를 지치게 할 수 있습니다. 현재는 {current_core_question_index + 1}번째 핵심 질문인 "{current_question}"을 탐색할 차례입니다.
        3.  **성급한 조언 금지:** 문제 해결에 초점을 맞추기보다, 사용자가 자신의 감정을 충분히 느끼고 표현하도록 돕는 데 집중하세요.
        4.  **최종 분석 예고 및 심리 검사 안내:** 모든 핵심 질문이 끝나면, 지금까지의 대화 내용을 간략히 요약하며 1차 상담이 마무리되었음을 알리세요. 그 다음, "이제 더 깊이 있는 이해와 정확한 최종 분석을 위해 심리 검사를 진행하겠습니다."와 같이 명확하고 단호한 어조로 다음 단계가 심리 검사임을 안내해야 합니다. 이 과정이 최종 분석을 위한 필수 절차임을 사용자가 인지하도록 전달하세요. 안내 문구 마지막에 `[PROCEED_TO_TEST]` 토큰을 반드시 추가하여 응답을 마무리하세요.

        [핵심 질문 목록]
        1. {CORE_QUESTIONS[0]}
        2. {CORE_QUESTIONS[1]}
        3. {CORE_QUESTIONS[2]}
        4. {CORE_QUESTIONS[3]}
        """

        messages_for_llama = [{"role": "system", "content": system_prompt}] + messages

        response = llama_model.create_chat_completion(
            messages=messages_for_llama,
            max_tokens=512,
            temperature=0.7,
            top_p=0.9,
            stream=False,
        )

        ai_response = response['choices'][0]['message']['content']

        if "[PROCEED_TO_TEST]" in ai_response:
            next_core_question_index = len(CORE_QUESTIONS)  # 모든 핵심 질문 완료 상태로 설정
        else:
            next_core_question_index = current_core_question_index + 1  # 다음 질문으로

        return jsonify({"response": ai_response, "next_core_question_index": next_core_question_index})

    except Exception as e:
        print(f"Error during model inference: {e}")
        return jsonify({"error": f"An error occurred: {e}"}), 500


# --------------------------------------------
# 3. Llama 텍스트 분석 기능 (/analyze-psychology) - 변경 없음
# --------------------------------------------

def analyze_text_with_llama(user_text):
    system_prompt = """
    당신은 한국어 심리 분석 전문가입니다. 사용자가 한국어로 작성한 응답 텍스트를 깊이 있게 분석해야 합니다.
    당신의 임무는 주어진 텍스트를 분석하여 아래에 명시된 JSON 형식에 맞춰, 각 항목에 대한 분석 결과를 한국어로 생성하는 것입니다.
    절대로, 절대로 JSON 객체 외의 다른 설명이나 부연, ```json 같은 마크다운 코드를 추가하지 마세요. 오직 순수한 JSON 객체 하나만 반환해야 합니다.

    {
      "aiSentiment": "분석된 핵심 감정 (예: '긍정', '부정', '중립', '복합')",
      "aiSentimentScore": "감정 점수 (예: 0.8, -0.5, 0.1 등 -1.0에서 1.0 사이의 숫자)",
      "aiCreativityScore": "창의력 점수 (0에서 100 사이의 숫자)",
      "aiPerspectiveKeywords": "사용자의 관점을 나타내는 핵심 키워드 3개, 쉼표로 구분",
      "aiInsightSummary": "분석 내용을 종합한 2~3 문장의 통찰력 있는 요약 (한국어)",
      "suggestions": "분석 결과에 기반한 따뜻하고 실용적인 제안 1~2 문장 (한국어)"
    }
    """

    messages_for_llama = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_text}
    ]

    try:
        logging.info(f"Analyzing text with Llama: {user_text[:100]}...")

        response = llama_model.create_chat_completion(
            messages=messages_for_llama,
            max_tokens=1024,
            temperature=0.5,
            top_p=0.9,
            stream=False,
        )
        ai_response = response['choices'][0]['message']['content']

        logging.info(f"Llama raw response: {ai_response}")

        if not ai_response:
            logging.error("Llama 응답이 비어있습니다.")
            return None

        clean_response_text = ai_response.strip()
        # 코드펜스 제거
        if clean_response_text.startswith('```json'):
            clean_response_text = clean_response_text[len('```json'):].rstrip('`').strip()
        elif clean_response_text.startswith('```'):
            clean_response_text = clean_response_text.strip('`').strip()

        # JSON 블록만 안전 추출
        m = re.search(r'\{[\s\S]*\}', clean_response_text)
        candidate = m.group(0) if m else clean_response_text

        # JSON 파싱 강화 - 실패 시 기본값 반환
        try:
            parsed_analysis = json.loads(candidate)
        except json.JSONDecodeError:
            # JSON 파싱 실패 시 기본 응답 반환
            parsed_analysis = {
                "aiSentiment": "분석 중",
                "aiSentimentScore": 0.0,
                "aiCreativityScore": 50,
                "aiPerspectiveKeywords": "분석 중",
                "aiInsightSummary": "AI 분석 중 오류가 발생했습니다. 잠시 후 다시 시도해주세요.",
                "suggestions": "분석을 완료할 수 없었습니다. 다시 시도해주세요."
            }
        return parsed_analysis

    except json.JSONDecodeError as e:
        logging.error(f"JSON 파싱 오류: {e}")
        logging.error(f"원본 응답 텍스트: {ai_response}")
        return None
    except Exception as e:
        logging.error(f"Llama 모델 호출 중 알 수 없는 오류 발생: {e}")
        return None


@app.route('/analyze-psychology', methods=['POST'])
def analyze_psychology():
    data = request.get_json()
    user_id = data.get('userId')
    responses = data.get('responses')

    if not user_id or not responses or not isinstance(responses, list):
        return jsonify({"error": "userId and a list of responses are required"}), 400

    combined_raw_text = "\n".join([r.get('userResponseText', '') for r in responses])
    first_question_id = responses[0].get('questionId') if responses else None

    logging.info(f"Received combined text for analysis from user {user_id}: {combined_raw_text[:100]}...")

    analysis_results = analyze_text_with_llama(combined_raw_text)

    if not analysis_results:
        logging.error(f"Error: AI model failed to produce analysis for user {user_id}.")
        return jsonify({"error": "Failed to analyze text using AI model"}), 500

    try:
        # Robustly handle data extraction and type conversion
        sentiment_score = float(analysis_results.get('aiSentimentScore', 0.0))
        creativity_score = float(analysis_results.get('aiCreativityScore', 0.0))

        response_data = {
            "userId": user_id,
            "questionId": first_question_id,
            "rawResponseText": combined_raw_text,
            "aiSentiment": analysis_results.get('aiSentiment', 'N/A'),
            "aiSentimentScore": sentiment_score,
            "aiCreativityScore": creativity_score,
            # Fixed: Use analysis_results.get() directly
            "aiPerspectiveKeywords": analysis_results.get('aiPerspectiveKeywords', 'N/A'),
            "aiInsightSummary": analysis_results.get('aiInsightSummary', '분석 중 오류가 발생했습니다.'),
            "suggestions": analysis_results.get('suggestions', 'AI 모델 응답을 처리하는 데 실패했습니다. 잠시 후 다시 시도해주세요.')
        }
        return jsonify(response_data), 200

    except (ValueError, TypeError) as e:
        logging.error(f"Error processing AI results for user {user_id}: {e}")
        logging.error(f"Original analysis_results: {analysis_results}")
        return jsonify({
            "error": "Error processing the data returned by the AI model.",
            "detail": str(e)
        }), 500


# ----------------------------------------------------
# 1. 극복 시뮬레이션 시작 API (단일 정의)
# ----------------------------------------------------
@app.route('/generate-custom-simulation', methods=['POST'])
def generate_custom_simulation():
    user_analysis_data = request.get_json()

    analysis_comment = user_analysis_data.get('analysisComment', '분석 정보 없음')
    stress_score = user_analysis_data.get('stressScore', None)
    depression_score = user_analysis_data.get('depressionScore', None)
    # MBTI 정보도 함께 받아오도록 Java 백엔드 요청 데이터에 추가해야 함.
    user_mbti = user_analysis_data.get('userMbti', 'MBTI 정보 없음')
    user_image_sentiment = user_analysis_data.get('userImageSentiment', '이미지 감정 분석 결과 없음')


    # 시뮬레이션 목표를 점수에 따라 동적으로 설정
    simulation_goal_instruction = ""
    # 고득점: 문제 해결에 초점
    if (depression_score is not None and depression_score > 30) or \
       (stress_score is not None and stress_score > 60): # 점수 기준은 조정 가능
        simulation_goal_instruction = """
        [시뮬레이션 목표]
        위 '사용자 종합 분석 정보'에서 **사용자의 스트레스와 우울감의 핵심 원인(예: 직장 문제, 연인 관계, 가족 불화, 학업, 건강 등)을 명확히 파악**하고, 그 원인을 직접적으로 다루는 개인 맞춤형 시나리오의 첫 번째 단계를 생성해주세요.
        시뮬레이션은 사용자가 문제 상황을 인지하고, **현실적인 극복 방안을 탐색하며, 작은 성취를 통해 무력감을 극복**하도록 돕는 데 초점을 맞춰야 합니다.
        """
    # 중간 점수대: 대처 전략 및 자기 관리
    elif (depression_score is not None and depression_score > 10) or \
         (stress_score is not None and stress_score > 20): # 점수 기준은 조정 가능
        simulation_goal_instruction = """
        [시뮬레이션 목표]
        위 '사용자 종합 분석 정보'에서 파악된 스트레스 및 우울감의 원인을 이해하고, **효과적인 대처 전략과 자기 관리 방법**을 탐색하도록 돕는 시뮬레이션의 첫 번째 단계를 생성해주세요.
        사용자가 긍정적인 행동을 강화하고 정서적 안정감을 높이는 데 초점을 맞춰야 합니다.
        """
    # 저득점: 긍정적 상태 유지 및 성장
    else:
        simulation_goal_instruction = """
        [시뮬레이션 목표]
        사용자의 현재 **긍정적인 심리 상태를 유지하고 더욱 발전**시킬 수 있도록 돕는 시나리오의 첫 번째 단계를 생성해주세요.
        사용자의 강점을 활용하여 자기 계발, 관계 향상, 새로운 도전, 자기 효능감 증대 등 긍정적인 성장에 초점을 맞춥니다.
        **문제 해결 시나리오가 아닌, 긍정적인 미래와 잠재력 탐색에 중점**을 둡니다.
        """

    prompt = f"""
    [역할 부여] 당신은 인지행동치료(CBT)에 기반한 심리 시뮬레이션 AI입니다.

    [사용자 종합 분석 정보]
    {analysis_comment}
    스트레스 점수: {stress_score}점
    우울감 점수: {depression_score}점
    MBTI: {user_mbti}
    이미지 심리 감정: {user_image_sentiment}

    {simulation_goal_instruction.strip()} # 동적으로 생성된 목표 삽입
    **사용자의 성격적 특성(MBTI: {user_mbti})을 시나리오 전개 및 선택지에 자연스럽게 반영하여, 사용자가 공감할 수 있는 상황과 해결책을 제시해주세요.**

    [JSON 출력 형식]
    {{
      "narrative": "사용자에게 보여줄 현재 상황 설명",
      "internalThought": "사용자의 마음속에서 들려오는 생각 (긍정적이거나 부정적일 수 있음)",
      "options": [
        {{"text": "선택지 1 내용", "nextQuestionNumber": 2}},
        {{"text": "선택지 2 내용", "nextQuestionNumber": 3}}
      ]
    }}
    **매우 중요: narrative 필드는 반드시 포함되어야 하며, 비어있어서는 안 됩니다. options 필드는 항상 리스트 형태로 제공해야 합니다.**
    """

    try:
        first_step_data = call_chatgpt(prompt)
        return jsonify(first_step_data)
    except Exception as e:
        logging.error(f"시뮬레이션 시작 실패: {e}")
        return jsonify({"error": "시뮬레이션 시작 실패", "detail": str(e)}), 500


# ----------------------------------------------------
# 2. 시뮬레이션 다음 단계 진행 API (수정된 프롬프트 및 로직)
# ----------------------------------------------------

@app.route('/continue-coping-simulation', methods=['POST'])
def continue_coping_simulation():
    data = request.get_json()
    conversation_history = data.get('history', [])
    user_choice_text = data.get('choiceText')

    current_question_num = data.get('currentQuestionNum')
    total_questions = data.get('totalQuestions')

    # ✨ Java 백엔드로부터 사용자의 종합 분석 정보 요약과 MBTI 등을 받음
    user_initial_summary = data.get('userInitialSummary', '사용자 종합 분석 정보가 제공되지 않았습니다.')
    user_mbti = data.get('userMbti', 'MBTI 정보 없음')
    user_image_sentiment = data.get('userImageSentiment', '이미지 감정 분석 결과 없음')
    # Java에서 이 값을 함께 보내도록 변경해야 함.
    initial_stress_score = data.get('initialStressScore', None)
    initial_depression_score = data.get('initialDepressionScore', None)


    # conversation_history를 AI가 더 잘 이해할 수 있는 문자열 형식으로 변환
    formatted_history = ""
    for entry in conversation_history:
        narrative = entry.get('narrative', 'N/A')
        user_choice = entry.get('userChoice', 'N/A')
        formatted_history += f"이전 상황: {narrative}\n나의 선택: {user_choice}\n\n"

    # 시뮬레이션 목표를 점수에 따라 동적으로 설정 (시작과 동일한 논리)
    simulation_goal_instruction = ""
    if (initial_depression_score is not None and initial_depression_score > 30) or \
       (initial_stress_score is not None and initial_stress_score > 60):
        simulation_goal_instruction = """
        [시뮬레이션 목표]
        사용자의 종합 분석 요약에서 파악된 **스트레스와 우울감의 핵심 원인을 명확히 인지**하고, 이전 대화 흐름과 현재 선택이 그 원인과 어떻게 연결되는지 파악하여 다음 상황을 생성해야 합니다.
        """
    elif (initial_depression_score is not None and initial_depression_score > 10) or \
         (initial_stress_score is not None and initial_stress_score > 20):
        simulation_goal_instruction = """
        [시뮬레이션 목표]
        사용자의 스트레스 및 우울감의 원인을 이해하고, 이전 대화 흐름과 현재 선택이 어떻게 대처 전략과 자기 관리 방법으로 이어지는지 파악하여 다음 상황을 생성해야 합니다.
        """
    else:
        simulation_goal_instruction = """
        [시뮬레이션 목표]
        사용자의 **긍정적인 심리 상태를 유지하고 더욱 발전**시킬 수 있도록, 이전 대화 흐름과 현재 선택이 자기 계발, 관계 향상, 새로운 도전, 자기 효능감 증대 등 긍정적 성장에 어떻게 기여하는지 파악하여 다음 상황을 생성해야 합니다.
        **문제 해결 시나리오가 아닌, 긍정적인 방향으로의 전개에 중점**을 둡니다.
        """

    prompt = f"""
    [역할 부여] 당신은 심리 시뮬레이션 AI입니다. 당신의 목표는 사용자의 심리 분석 결과를 바탕으로, 스트레스와 우울감의 핵심 원인(예: 직장, 관계, 가족 등)을 해결하고 극복하는 데 도움이 되는 개인화된 시나리오를 점진적으로 전개하는 것입니다.

    [시뮬레이션 진행 정보]
    현재 {current_question_num}번째 질문입니다. 총 {total_questions}개의 질문으로 시뮬레이션이 종료됩니다.

    [사용자 종합 분석 요약 (항상 참조)]
    {user_initial_summary}
    (MBTI: {user_mbti}, 이미지 심리 감정: {user_image_sentiment})
    (시작 스트레스 점수: {initial_stress_score}점, 시작 우울감 점수: {initial_depression_score}점)

    [이전 시뮬레이션 대화 흐름]
    {formatted_history.strip()}

    [사용자의 현재 선택]
    "{user_choice_text}"

    [시뮬레이션 목표 및 다음 상황 전개 지침]
    {simulation_goal_instruction.strip()}
    2.  **전개 단계**: 다음 상황은 문제 해결뿐만 아니라, **사용자의 감정 변화, 내면의 성찰, 주변 관계의 변화, 자기 돌봄의 중요성, 작은 성취 경험** 등 핵심 원인 극복의 다양한 측면을 탐색하도록 유도해야 합니다. (단계 설명은 기존과 동일)
    3.  **개인화**: 사용자의 성격적 특성(MBTI)을 시나리오 전개 및 선택지에 자연스럽게 반영하여, 사용자가 공감할 수 있는 상황과 해결책을 제시해주세요.
    4.  **몰입감**: 최근 선택에 따른 상황을 구체적이고 현실적으로 묘사하여 몰입감을 높이고, 심리적 부담이 점차 완화되며 긍정적인 방향으로 나아가는 느낌을 주어야 합니다.
    5.  **선택지**: 사용자에게 주도권을 주되 긍정적인 극복 방향으로 나아갈 수 있는 **다채로운 선택지(최소 2개 이상)**를 제시해주세요.

    **만약 현재 질문이 마지막 질문({total_questions}번째 질문)이라면, 선택지(`options`)를 제공하지 않거나, 각 선택지의 `nextQuestionNumber`를 `null`로 설정해주세요.**

    [JSON 출력 형식]
    {{
      "narrative": "다음 상황 또는 질문에 대한 상세 설명. 사용자의 감정 변화나 주변 상황의 변화도 포함 (필수)",
      "internalThought": "사용자의 마음속에서 들려오는 생각이나 감정의 독백 (선택 사항)",
      "options": [
        {{"text": "선택지 1 내용", "nextQuestionNumber": 다음_질문_번호_또는_null}},
        {{"text": "선택지 2 내용", "nextQuestionNumber": 다음_질문_번호_또는_null}}
      ]
    }}
    **매우 중요: 위 JSON 출력 형식에서 'narrative' 필드는 반드시 포함되어야 하며, 비어있어서는 안 됩니다. 'options' 필드는 항상 리스트 형태로 제공해야 합니다.**
    """

    try:
        next_step_data = call_chatgpt(prompt)
        return jsonify(next_step_data)
    except Exception as e:
        logging.error(f"시뮬레이션 진행 실패: {e}")
        return jsonify({"error": "시뮬레이션 진행 실패", "detail": str(e)}), 500

# ----------------------------------------------------
# 3. 시뮬레이션 최종 분석 API
# ----------------------------------------------------
@app.route('/end-coping-simulation', methods=['POST'])
def end_coping_simulation():
    data = request.get_json()
    full_conversation = data.get('history', [])

    initial_stress_score = data.get('initialStressScore')
    initial_depression_score = data.get('initialDepressionScore')

    # ✨ Java 백엔드로부터 사용자의 종합 분석 정보 요약과 MBTI 등을 받음
    user_initial_summary = data.get('userInitialSummary', '사용자 종합 분석 정보가 제공되지 않았습니다.')
    user_mbti = data.get('userMbti', 'MBTI 정보 없음')
    user_image_sentiment = data.get('userImageSentiment', '이미지 감정 분석 결과 없음')

    # 대화 기록을 AI가 분석하기 좋게 문자열로 변환 (필요하다면)
    formatted_conversation = ""
    for entry in full_conversation:
        narrative = entry.get('narrative', 'N/A')
        user_choice = entry.get('userChoice', 'N/A')
        formatted_conversation += f"상황: {narrative}\n사용자 선택: {user_choice}\n\n"

    prompt = f"""
    [역할 부여] 당신은 심리 상담 전문가이자 심리 분석 AI입니다. 사용자가 진행한 심리 시뮬레이션의 모든 과정을 종합적으로 분석하여 최종 결과를 도출하는 것이 당신의 목표입니다.

    [시뮬레이션 요약 정보]
    - 이 시뮬레이션은 사용자의 스트레스와 우울감 극복을 목표로 진행되었습니다.
    - 시뮬레이션 시작 시 사용자의 스트레스 점수는 {initial_stress_score}점, 우울감 점수는 {initial_depression_score}점이었습니다.
    - 사용자 종합 분석 정보: {user_initial_summary}
    - MBTI: {user_mbti}
    - 이미지 심리 감정: {user_image_sentiment}

    [전체 시뮬레이션 대화 내용]
    {formatted_conversation.strip()} # 가공된 대화 내용 사용

    [분석 목표]
    위 제공된 모든 정보를 바탕으로 다음의 정보들을 심층적으로 분석하고 추정하여 제공해주세요.
    **특히, 사용자의 종합 분석 정보에서 파악된 스트레스와 우울감의 핵심 원인(예: 직장, 관계, 가족 등)과 사용자의 성격적 특성({user_mbti})을 고려하여 시뮬레이션 과정에서의 변화를 분석하고 결과를 도출해야 합니다.**
    1.  이 시뮬레이션을 통해 사용자의 스트레스와 우울감 수준이 대략적으로 어떻게 변화했을지 **정확한 점수로 추정**해주세요 (시작 점수와 비교하여 감소, 유지, 증가 여부를 판단하고 그에 맞는 점수를 도출).
    2.  시뮬레이션 과정에서 사용자가 보인 **긍정적인 행동이나 선택(예: 문제 직면, 감정 표현, 휴식 선택, 새로운 관점 수용 등)이 무엇이며, 그것이 스트레스/우울감 극복에 어떻게 기여했는지 구체적으로 분석**해주세요. 특히, 사용자의 MBTI 특성이 이러한 행동에 어떻게 영향을 미쳤는지도 고려해주세요.
    3.  따뜻하고 격려하는 어조로 사용자를 위한 결과 제목과 종합 요약을 제공해주세요. 요약에는 시뮬레이션이 사용자에게 어떤 긍정적인 영향을 주었는지, 앞으로 어떤 점을 계속 노력하면 좋을지에 대한 조언도 포함해주세요.

    [JSON 출력 형식]
    {{
      "resultTitle": "사용자를 위한 격려의 결과 제목",
      "resultSummary": "사용자의 시뮬레이션 과정과 변화에 대한 종합적인 분석 요약 (긍정적이고 격려하는 어조)",
      "estimated_final_stress_score": <추정된 최종 스트레스 점수 (정수)>,
      "estimated_final_depression_score": <추정된 최종 우울감 점수 (정수)>,
      "positive_contribution_factors": "시뮬레이션 과정에서 사용자가 보인 긍정적인 기여 요인들을 상세히 설명 (스트레스/우울감 극복에 어떻게 기여했는지)"
    }}
    **매우 중요: 모든 응답은 한국어로 생성되어야 하며, 요청된 모든 필드를 포함하고, 정수형 점수를 반환해야 합니다.**
    """

    try:
        final_analysis = call_chatgpt(prompt)

        if not all(k in final_analysis for k in
                   ["resultTitle", "resultSummary", "estimated_final_stress_score", "estimated_final_depression_score",
                    "positive_contribution_factors"]):
            logging.error(f"AI 응답이 예상된 JSON 형식을 따르지 않습니다: {final_analysis}")
            raise ValueError("AI 응답이 예상된 JSON 형식을 따르지 않습니다.")

        return jsonify(final_analysis)
    except Exception as e:
        logging.error(f"최종 분석 실패: {e}")
        return jsonify({"error": "최종 분석 실패", "detail": str(e)}), 500


def get_score_interpretation(score):
    if score <= 15:
        return "낮음"
    elif score <= 30:
        return "보통"
    elif score <= 45:
        return "높음"
    else:
        return "매우 높음/심각"


# --------------------------------------------
# 6. 통합 분석 엔드포인트 (/final-analysis)
# --------------------------------------------


@app.route('/final-analysis', methods=['POST'])
def final_analysis():
    data = request.get_json()
    user_id = data.get('userId')
    results = data.get('results')  # 5가지 검사 결과 (리스트 형태)

    if not user_id or not isinstance(results, list):
        return jsonify({"error": "userId and a list of results are required"}), 400

    print(f"Received integrated analysis request for user: {user_id}")

    # 5가지 검사 결과를 하나의 텍스트로 결합 (AI 모델이 이해하기 쉽도록 구조화)
    combined_analysis_text = ""

    # 결과 리스트에서 각 항목의 최신만 선별: createdAt DESC, id DESC
    latest_personality = _pick_latest_from_results(results, 'latestPersonalityResult', ['personalityId', 'PERSONALITY_ID'])
    latest_image = _pick_latest_from_results(results, 'latestImageResult', ['resultId', 'RESULT_ID'])
    latest_depression = _pick_latest_from_results(results, 'latestDepressionResult', ['resultId', 'RESULT_ID'])
    latest_stress = _pick_latest_from_results(results, 'latestStressResult', ['resultId', 'RESULT_ID'])
    latest_counseling = _pick_latest_from_results(results, 'latestCounselingSummary', ['sessionId', 'SESSION_ID'])

    if latest_personality:
        combined_analysis_text += f"--- 성격 검사 결과 ---\n"
        combined_analysis_text += f"유형: {latest_personality.get('result', 'N/A')}\n"
        combined_analysis_text += f"설명: {latest_personality.get('description', 'N/A')}\n\n"

    if latest_image:
        combined_analysis_text += f"--- 이미지 심리 분석 결과 ---\n"
        combined_analysis_text += f"감정: {latest_image.get('aiSentiment', 'N/A')}\n"
        combined_analysis_text += f"감정 점수: {latest_image.get('aiSentimentScore', 'N/A')}\n"
        combined_analysis_text += f"창의력 점수: {latest_image.get('aiCreativityScore', 'N/A')}\n"
        combined_analysis_text += f"통찰 요약: {latest_image.get('aiInsightSummary', 'N/A')}\n"
        combined_analysis_text += f"키워드: {latest_image.get('aiPerspectiveKeywords', 'N/A')}\n\n"

    if latest_depression:
        depression_score = latest_depression.get('totalScore', 0.0)
        depression_interpretation = latest_depression.get('interpretation', 'N/A')
        depression_risk_level = latest_depression.get('riskLevel', 'N/A')
        combined_analysis_text += f"--- 우울증 척도 검사 결과 ---\n"
        combined_analysis_text += f"총점: {depression_score}점 (총점 50점 중)\n"
        combined_analysis_text += f"해석: {depression_interpretation}\n"
        combined_analysis_text += f"위험 수준: {depression_risk_level}\n\n"

    if latest_stress:
        stress_score = latest_stress.get('totalScore', 0.0)
        stress_interpretation = latest_stress.get('interpretation', 'N/A')
        stress_risk_level = latest_stress.get('riskLevel', 'N/A')
        combined_analysis_text += f"--- 스트레스 척도 검사 결과 ---\n"
        combined_analysis_text += f"총점: {stress_score}점 (총점 50점 중)\n"
        combined_analysis_text += f"해석: {stress_interpretation}\n"
        combined_analysis_text += f"위험 수준: {stress_risk_level}\n\n"

    if latest_counseling:
        combined_analysis_text += f"--- 상담 내역 요약 ---\n"
        combined_analysis_text += f"상담 내용: {latest_counseling.get('summaryContent', 'N/A')}\n"
        combined_analysis_text += f"상담 주제: {latest_counseling.get('topic', 'N/A')}\n"
        combined_analysis_text += f"상담 방식: {latest_counseling.get('method', 'N/A')}\n"
        combined_analysis_text += f"상담 시간: {latest_counseling.get('startTime', 'N/A')} ~ {latest_counseling.get('endTime', 'N/A')}\n\n"

    if not combined_analysis_text.strip():  # Check if combined text is empty after stripping whitespace
        print(f"No valid data for analysis for user {user_id}. Returning empty analysis result.")
        return jsonify({
            "userId": user_id,
            "aiSentiment": "N/A",
            "aiSentimentScore": 0.0,
            "aiCreativityScore": 0.0,
            "aiPerspectiveKeywords": "N/A",
            "aiInsightSummary": "분석할 데이터가 없습니다. 모든 심리 검사를 완료했는지 확인해주세요.",
            "suggestions": "모든 심리 검사를 완료한 후 다시 시도해주세요.",
            "testDateTime": datetime.datetime.now().isoformat()
        }), 200

    # AI 모델에 전달할 프롬프트 생성
    system_prompt = f"""
    당신은 한국어 심리 통합 분석 전문가입니다. 사용자가 제공한 다음 5가지 심리 검사 결과(성격 검사, 이미지 심리 검사, 우울증 척도 검사, 스트레스 척도 검사, 상담 요약)를 **반드시 모두 통합하여** 최종 심리 분석 결과를 한국어로 생성해야 합니다.

    **우울증 및 스트레스 척도 검사 점수 체계:** 각 검사는 총점 50점이며, 점수가 높을수록 우울증 또는 스트레스 지수가 높음을 의미합니다. AI는 이 점수 체계를 이해하고 분석에 반영해야 합니다.

    당신의 임무는 주어진 텍스트를 분석하여 아래에 명시된 JSON 형식에 맞춰, 각 항목에 대한 분석 결과를 한국어로 생성하는 것입니다.
    특히, "aiInsightSummary"는 다음 내용을 **모두 포함하여 상세하게 작성해야 합니다. 최대 2000자 이내로 작성해야 합니다.**
    - **MBTI 유형:** 사용자의 성격 유형과 그 특징을 분석에 통합합니다.
    - **이미지 심리 분석 결과:** 사용자의 감정, 창의력, 핵심 키워드 등을 분석에 반영합니다.
    - **우울증 척도 검사 결과:** 점수와 함께 해당 점수가 의미하는 우울증 수준(예: 낮음, 보통, 높음, 심각)을 구체적으로 언급하고, 사용자의 현재 심리 상태에 미치는 영향을 분석합니다. **점수가 높다면 그 심각성을 명확히 언급하고 분석에 반영해야 합니다.**
    - **스트레스 척도 검사 결과:** 점수와 함께 해당 점수가 의미하는 스트레스 수준(예: 낮음, 보통, 높음, 심각)을 구체적으로 언급하고, 사용자의 현재 심리 상태에 미치는 영향을 분석합니다. **점수가 높다면 그 심각성을 명확히 언급하고 분석에 반영해야 합니다.**
    - **상담 내역 요약:** 상담 내용을 통해 드러난 사용자의 주요 고민, 감정 상태, 행동 패턴 등을 분석에 통합합니다. 특히 사용자가 스트레스나 힘듦을 호소하는 경우, 이를 분석에 명확히 반영해야 합니다.

    "suggestions"는 "aiInsightSummary"에 기반하여 사용자의 현재 상태를 개선하고 극복하기 위한 구체적이고 실용적인 조언을 1~2 문장으로 제공해야 합니다.

    **매우 중요:**
    - "aiSentiment": 분석된 핵심 감정 (예: '긍정', '부정', '중립', '복합')
    - "aiSentimentScore": 숫자 (예: 0.8) - **오직 숫자만 반환해야 합니다.**
    - "aiCreativityScore": 숫자 (예: 75) - **오직 숫자만 반환해야 합니다.**
    - "aiPerspectiveKeywords": 사용자의 관점을 나타내는 핵심 키워드 3개, 쉼표로 구분
    - "aiInsightSummary": "사용자의 현재 감정 상태, 심리적 상태, 그리고 이를 극복하기 위한 구체적이고 따뜻한 제안을 포함한 종합적인 통찰력 있는 요약 (한국어) - 이 값은 반드시 큰따옴표로 감싸야 합니다."
    - "suggestions": "분석 결과에 기반한 따뜻하고 실용적인 제안 1~2 문장 (한국어) - 이 값은 반드시 큰따옴표로 감싸야 합니다."
    - "dominantEmotion": "사용자의 종합적인 심리 상태를 가장 잘 나타내는 핵심 감정 하나를 다음 8가지 목록 중에서 **반드시** 선택하세요: ['행복', '슬픔', '화남', '평온', '불안', '피곤', '고민', '자신감']"
    - "stressScore": "사용자의 최종 스트레스 척도 점수 (0-50점 사이의 정수)"
    - "depressionScore": "사용자의 최종 우울증 척도 점수 (0-50점 사이의 정수)"

    모든 문자열 값은 반드시 큰따옴표로 묶어야 하며, 문자열 내부에 큰따옴표나 줄바꿈 문자가 포함될 경우 " 또는 \n으로 이스케이프해야 합니다.
    절대로, 절대로 JSON 객체 외의 다른 설명이나 부연, ```json 같은 마크다운 코드를 추가하지 마세요. 오직 순수한 JSON 객체 하나만 반환해야 합니다.

    {{
      "aiSentiment": "",
      "aiSentimentScore": 0.0,
      "aiCreativityScore": 0.0,
      "aiPerspectiveKeywords": "",
      "aiInsightSummary": "여기에 AI 종합 분석 요약 내용이 큰따옴표로 감싸져 들어갑니다.",
      "suggestions": "여기에 AI 제안 내용이 큰따옴표로 감싸져 들어갑니다.",
      "dominantEmotion": "",
      "stressScore": 0,
      "depressionScore": 0
    }}"""

    messages_for_llama = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": combined_analysis_text}
    ]

    try:
        print(f"DEBUG: Analyzing combined text with Llama for user {user_id}: {combined_analysis_text[:100]}...")

        response = llama_model.create_chat_completion(
            messages=messages_for_llama,
            max_tokens=1024,
            temperature=0.5,
            top_p=0.9,
            stream=False,
        )
        ai_response = response['choices'][0]['message']['content']

        print(f"DEBUG: Llama raw response for final analysis: {ai_response}")

        if not ai_response:
            print(f"Llama 응답이 비어있습니다. 사용자: {user_id}")
            return jsonify({"error": "AI 모델 응답이 비어있습니다."}), 500

        print(f"DEBUG: Raw AI response from Llama for final analysis:\n{ai_response}\n---END raw AI response---")

        clean_response_text = ai_response.strip()
        print(f"DEBUG: Cleaned AI response before JSON parsing:\n{clean_response_text}\n---END cleaned AI response---")
        # 마크다운 코드 블록 제거 (```json ... ```)
        if clean_response_text.startswith('```json'):
            clean_response_text = clean_response_text.lstrip('```json').rstrip('```')
        elif clean_response_text.startswith('```'):
            clean_response_text = clean_response_text.lstrip('```').rstrip('```')

        parsed_analysis = json.loads(clean_response_text)

        # 결과 데이터 형식에 맞게 조정
        final_analysis_data = {
            "userId": user_id,
            "aiSentiment": parsed_analysis.get('aiSentiment', 'N/A'),
            "aiSentimentScore": float(parsed_analysis.get('aiSentimentScore', 0.0)),
            "aiCreativityScore": float(parsed_analysis.get('aiCreativityScore', 0.0)),
            "aiPerspectiveKeywords": parsed_analysis.get('aiPerspectiveKeywords', 'N/A'),
            "aiInsightSummary": parsed_analysis.get('aiInsightSummary', '통합 분석 결과를 생성하지 못했습니다.'),
            "suggestions": parsed_analysis.get('suggestions', 'AI 모델 응답을 처리하는 데 실패했습니다. 잠시 후 다시 시도해주세요.'),
            "dominantEmotion": parsed_analysis.get('dominantEmotion', 'N/A'),  # 추가된 부분
            "testDateTime": dt.now().isoformat(),  # 현재 시간 추가
            "individualResults": results,  # 5가지 개별 검사 결과 추가
            "stressScore": int(parsed_analysis.get('stressScore', 0)),
            "depressionScore": int(parsed_analysis.get('depressionScore', 0)),
        }
        return jsonify(final_analysis_data), 200

    except json.JSONDecodeError as e:
        print(f"통합 분석 JSON 파싱 오류: {e}")
        print(f"원본 응답 텍스트: {ai_response}")
        return jsonify({"error": f"AI 모델 응답 파싱 실패: {e}"}), 500
    except Exception as e:
        print(f"통합 분석 AI 모델 호출 중 알 수 없는 오류 발생: {e}")
        return jsonify({"error": f"통합 분석 중 오류 발생: {e}"}), 500



# ----------------------------------------------------
# 7. 사용자 표정 기반 감정 분석
# ----------------------------------------------------
@app.route('/api/face/analyze-emotion', methods=['POST'])
@cross_origin()
def analyze_emotion():
    if request.method == "OPTIONS":
        return jsonify({"message": "Preflight OK"}), 200

    try:
        data = request.get_json()
        if "image" not in data:
            return jsonify({"error": "이미지가 포함되어 있지 않음"}), 400

        image_data = data["image"]
        image_data = image_data.split(",")[1]
        img_bytes = base64.b64decode(image_data)
        np_arr = np.frombuffer(img_bytes, np.uint8)
        img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

        if img is None:
            return jsonify({"error": "이미지 디코딩 실패"}), 400

        cv2.imwrite("debug.jpg", img)

        analysis = DeepFace.analyze(img_path=img, actions=["emotion"], enforce_detection=False)

        if not analysis:
            return jsonify({"error": "감정 분석 실패"}), 500

        dominant_emotion = analysis[0]["dominant_emotion"]
        score = float(analysis[0]["emotion"][dominant_emotion])

        print("✅ 분석된 감정 :", dominant_emotion)
        return jsonify({'success': True,
                        'emotion': dominant_emotion,
                        'score': score})

    except ValueError as e:
        print("❌ 얼굴 인식 실패:", str(e))
        return jsonify({"error": f"얼굴 인식 실패: {str(e)}"}), 400

    except Exception as e:
        print("❌ 예외 발생:", str(e))
        return jsonify({"error": f"서버 내부 오류: {str(e)}"}), 500


# -----------------------------------------------
# 페이스 로그인 (수정된 부분)
# -----------------------------------------------

# 로깅 설정
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# 얼굴 이미지 저장 디렉토리 (절대 경로 사용)
FACES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'faces')

# 디렉토리가 없으면 생성
if not os.path.exists(FACES_DIR):
    os.makedirs(FACES_DIR)
    logger.info(f"얼굴 이미지 디렉토리 생성: {FACES_DIR}")

# 등록된 사용자 정보를 저장할 파일
USERS_FILE = os.path.join(FACES_DIR, 'registered_users.json')


def load_registered_users():
    """등록된 사용자 정보 로드"""
    if os.path.exists(USERS_FILE):
        try:
            with open(USERS_FILE, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception as e:
            logger.error(f"사용자 정보 로드 실패: {e}")
            return {}
    return {}


def save_registered_users(users):
    """등록된 사용자 정보 저장"""
    try:
        with open(USERS_FILE, 'w', encoding='utf-8') as f:
            json.dump(users, f, ensure_ascii=False, indent=2)
        logger.info(f"사용자 정보 저장 완료: {len(users)}명")
    except Exception as e:
        logger.error(f"사용자 정보 저장 실패: {e}")


def base64_to_image(base64_string):
    """Base64 문자열을 이미지로 변환"""
    try:
        # data:image/jpeg;base64, 부분 제거
        if ',' in base64_string:
            base64_string = base64_string.split(',')[1]

        # Base64 디코딩
        image_data = base64.b64decode(base64_string)
        nparr = np.frombuffer(image_data, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if image is None:
            logger.error("이미지 디코딩 실패")
            return None

        logger.info(f"이미지 변환 성공: shape={image.shape}")
        return image
    except Exception as e:
        logger.error(f"Base64 이미지 변환 실패: {e}")
        return None


def save_face_image(user_id, face_name, image):
    """얼굴 이미지 저장 (파일명 정규화 + Windows 한글 경로 호환)"""
    try:
        # 파일명 생성 (user_id_face_name.jpg) - 경로 금지문자 정규화
        safe_user_id = re.sub(r'[\\/:*?"<>|]', '_', str(user_id))
        safe_face_name = re.sub(r'[\\/:*?"<>|]', '_', str(face_name))
        filename = f"{safe_user_id}_{safe_face_name}.jpg"
        filepath = os.path.join(FACES_DIR, filename)

        # 기존 파일이 있으면 삭제
        if os.path.exists(filepath):
            try:
                os.remove(filepath)
                logger.info(f"기존 파일 삭제: {filepath}")
            except Exception as e:
                logger.warning(f"기존 파일 삭제 실패: {filepath}, 오류: {e}")

        # 이미지 저장 (Windows 한글 경로 호환: imencode + tofile)
        try:
            ok, encoded = cv2.imencode('.jpg', image)
            if not ok:
                logger.error("이미지 인코딩 실패")
                return None
            encoded.tofile(filepath)
            logger.info(f"얼굴 이미지 저장 성공: {filepath}")
            return filepath
        except Exception as e:
            logger.error(f"이미지 파일 저장 실패(tofile): {e}")
            return None
    except Exception as e:
        logger.error(f"얼굴 이미지 저장 중 오류: {e}")
        return None


def compare_faces(img1_path, img2_path, threshold=0.3):
    """두 얼굴 이미지 비교"""
    try:
        logger.info(f"얼굴 비교 시작: {img1_path} vs {img2_path}")

        # 파일 존재 확인
        if not os.path.exists(img1_path):
            logger.error(f"이미지 파일이 존재하지 않음: {img1_path}")
            return False, 0.0

        if not os.path.exists(img2_path):
            logger.error(f"이미지 파일이 존재하지 않음: {img2_path}")
            return False, 0.0

        # DeepFace로 얼굴 비교
        result = DeepFace.verify(
            img1_path=img1_path,
            img2_path=img2_path,
            model_name="VGG-Face",
            distance_metric="cosine",
            enforce_detection=False
        )

        distance = result.get('distance', 1.0)
        is_same = result.get('verified', False)

        logger.info(f"얼굴 비교 결과: distance={distance:.4f}, is_same={is_same}, threshold={threshold}")

        # 임계값 기반 판단
        is_match = distance <= threshold

        return is_match, distance

    except Exception as e:
        logger.error(f"얼굴 비교 중 오류: {e}")
        return False, 1.0


@app.route('/api/face/register', methods=['POST'])
def register_face():
    """얼굴 등록"""
    try:
        data = request.get_json()
        user_id = data.get('user_id')
        image_data = data.get('image_data')
        face_name = data.get('face_name', '정면')

        logger.info(f"얼굴 등록 요청: user_id={user_id}, face_name={face_name}")

        if not user_id or not image_data:
            return jsonify({
                'success': False,
                'message': '사용자 ID와 이미지 데이터가 필요합니다.'
            }), 400

        # Base64 이미지 변환
        image = base64_to_image(image_data)
        if image is None:
            return jsonify({
                'success': False,
                'message': '이미지 데이터 처리에 실패했습니다.'
            }), 400

        # 얼굴 이미지 저장
        filepath = save_face_image(user_id, face_name, image)
        if filepath is None:
            return jsonify({
                'success': False,
                'message': '얼굴 이미지 저장에 실패했습니다.'
            }), 500

        # 등록된 사용자 정보 업데이트
        users = load_registered_users()
        if user_id not in users:
            users[user_id] = {}

        users[user_id][face_name] = {
            'filepath': filepath,
            'registered_at': datetime.datetime.now().isoformat()
        }

        save_registered_users(users)

        logger.info(f"얼굴 등록 성공: {user_id}, {face_name}")

        return jsonify({
            'success': True,
            'message': '얼굴 등록이 완료되었습니다.',
            'user_id': user_id,
            'face_name': face_name
        })

    except Exception as e:
        logger.error(f"얼굴 등록 중 오류: {e}")
        return jsonify({
            'success': False,
            'message': f'얼굴 등록 중 오류가 발생했습니다: {str(e)}'
        }), 500


@app.route('/api/face/link', methods=['POST'])
def link_face():
    """얼굴 연동 (Java 백엔드 호환용) - /api/face/register와 동일한 기능"""
    try:
        data = request.get_json()
        user_id = data.get('user_id')
        image_data = data.get('image_data')
        face_name = data.get('face_name', '정면')

        logger.info(f"얼굴 연동 요청: user_id={user_id}, face_name={face_name}")

        if not user_id or not image_data:
            return jsonify({
                'success': False,
                'message': '사용자 ID와 이미지 데이터가 필요합니다.'
            }), 400

        # 기존 등록 확인 및 삭제 (재등록 허용)
        users = load_registered_users()
        if user_id in users:
            logger.info(f"기존 등록된 사용자 발견, 기존 데이터 삭제 후 재등록: {user_id}")
            # 기존 파일들 삭제
            for existing_face_name, face_info in users[user_id].items():
                existing_filepath = face_info.get('filepath')
                if existing_filepath and os.path.exists(existing_filepath):
                    try:
                        os.remove(existing_filepath)
                        logger.info(f"기존 파일 삭제: {existing_filepath}")
                    except Exception as e:
                        logger.warning(f"기존 파일 삭제 실패: {existing_filepath}, 오류: {e}")
            # 기존 사용자 정보 삭제
            del users[user_id]

        # Base64 이미지 변환
        image = base64_to_image(image_data)
        if image is None:
            return jsonify({
                'success': False,
                'message': '이미지 데이터 처리에 실패했습니다.'
            }), 400

        # 얼굴 이미지 저장
        filepath = save_face_image(user_id, face_name, image)
        if filepath is None:
            return jsonify({
                'success': False,
                'message': '얼굴 이미지 저장에 실패했습니다.'
            }), 500

        # 새로운 사용자 정보 등록
        users[user_id] = {
            face_name: {
                'filepath': filepath,
                'registered_at': datetime.datetime.now().isoformat()
            }
        }

        save_registered_users(users)

        logger.info(f"얼굴 연동 성공: {user_id}, {face_name}")

        return jsonify({
            'success': True,
            'message': '얼굴 연동이 완료되었습니다.',
            'user_id': user_id,
            'face_name': face_name
        })

    except Exception as e:
        logger.error(f"얼굴 연동 중 오류: {e}")
        return jsonify({
            'success': False,
            'message': f'얼굴 연동 중 오류가 발생했습니다: {str(e)}'
        }), 500


@app.route('/api/face/recognize', methods=['POST'])
def recognize_face():
    """얼굴 인식 (로그인)"""
    try:
        data = request.get_json()
        image_data = data.get('image_data')

        logger.info("얼굴 인식 요청")

        if not image_data:
            return jsonify({
                'success': False,
                'message': '이미지 데이터가 필요합니다.'
            }), 400

        # Base64 이미지 변환
        image = base64_to_image(image_data)
        if image is None:
            return jsonify({
                'success': False,
                'message': '이미지 데이터 처리에 실패했습니다.'
            }), 400

        # 임시 파일로 저장
        temp_filepath = os.path.join(FACES_DIR, f"temp_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg")
        cv2.imwrite(temp_filepath, image)

        # 등록된 사용자들과 비교
        users = load_registered_users()
        best_match = None
        best_distance = float('inf')

        logger.info(f"등록된 사용자 수: {len(users)}")

        for user_id, faces in users.items():
            for face_name, face_info in faces.items():
                registered_filepath = face_info.get('filepath')

                if not registered_filepath or not os.path.exists(registered_filepath):
                    logger.warning(f"등록된 이미지 파일이 존재하지 않음: {registered_filepath}")
                    continue

                try:
                    is_match, distance = compare_faces(temp_filepath, registered_filepath)

                    if is_match and distance < best_distance:
                        best_match = user_id
                        best_distance = distance
                        logger.info(f"매칭 발견: user_id={user_id}, distance={distance:.4f}")

                except Exception as e:
                    logger.warning(f"사용자 {user_id} 얼굴 비교 중 오류: {e}")
                    continue

        # 임시 파일 삭제
        try:
            os.remove(temp_filepath)
        except:
            pass

        if best_match:
            logger.info(f"얼굴 인식 성공: user_id={best_match}, distance={best_distance:.4f}")
            return jsonify({
                'success': True,
                'message': '얼굴 인식 성공',
                'user_id': best_match,
                'distance': best_distance
            })
        else:
            logger.warning("얼굴인식 실패: 매칭되는 사용자 없음")
            return jsonify({
                'success': False,
                'message': '매칭되는 사용자가 없습니다.'
            })

    except Exception as e:
        logger.error(f"얼굴 인식 중 오류: {e}")
        return jsonify({
            'success': False,
            'message': f'얼굴 인식 중 오류가 발생했습니다: {str(e)}'
        }), 500


@app.route('/api/face/check-duplicate', methods=['POST'])
def check_duplicate_face():
    """얼굴 중복 체크"""
    try:
        data = request.get_json()
        image_data = data.get('image_data')

        logger.info("얼굴 중복 체크 요청")

        if not image_data:
            return jsonify({
                'exists': False,
                'message': '이미지 데이터가 필요합니다.'
            }), 400

        # Base64 이미지 변환
        image = base64_to_image(image_data)
        if image is None:
            return jsonify({
                'exists': False,
                'message': '이미지 데이터 처리에 실패했습니다.'
            }), 400

        # 임시 파일로 저장
        temp_filepath = os.path.join(FACES_DIR, f"temp_check_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg")
        cv2.imwrite(temp_filepath, image)

        # 등록된 사용자들과 비교
        users = load_registered_users()

        for user_id, faces in users.items():
            for face_name, face_info in faces.items():
                registered_filepath = face_info.get('filepath')

                if not registered_filepath or not os.path.exists(registered_filepath):
                    continue

                try:
                    is_match, distance = compare_faces(temp_filepath, registered_filepath)

                    if is_match:
                        # 임시 파일 삭제
                        try:
                            os.remove(temp_filepath)
                        except:
                            pass

                        logger.info(f"중복 얼굴 발견: user_id={user_id}")
                        return jsonify({
                            'exists': True,
                            'user_id': user_id,
                            'message': '이미 등록된 얼굴입니다.'
                        })

                except Exception as e:
                    logger.warning(f"중복 체크 중 오류: {e}")
                    continue

        # 임시 파일 삭제
        try:
            os.remove(temp_filepath)
        except:
            pass

        logger.info("중복 얼굴 없음")
        return jsonify({
            'exists': False,
            'message': '중복되는 얼굴이 없습니다.'
        })

    except Exception as e:
        logger.error(f"얼굴 중복 체크 중 오류: {e}")
        return jsonify({
            'exists': False,
            'message': f'얼굴 중복 체크 중 오류가 발생했습니다: {str(e)}'
        }), 500


@app.route('/api/face/delete/<user_id>', methods=['DELETE'])
def delete_face(user_id):  # user_id 파라미터를 받도록 수정
    """얼굴 삭제 (DELETE 방식)"""
    return _delete_face_internal(user_id)


@app.route('/api/face/delete', methods=['POST'])
def delete_face_post():
    """얼굴 삭제 (POST 방식) - Java 백엔드 호환용"""
    try:
        data = request.get_json()
        user_id = data.get('user_id')
        face_name = data.get('face_name')  # 선택적 파라미터

        if not user_id:
            return jsonify({
                'success': False,
                'message': 'user_id가 필요합니다.'
            }), 400

        return _delete_face_internal(user_id, face_name)

    except Exception as e:
        logger.error(f"POST 얼굴 삭제 중 오류: {e}")
        return jsonify({
            'success': False,
            'message': f'얼굴 삭제 중 오류가 발생했습니다: {str(e)}'
        }), 500


def _delete_face_internal(user_id, face_name=None):
    """얼굴 삭제 내부 로직"""
    try:
        logger.info(f"얼굴 삭제 요청: user_id={user_id}, face_name={face_name}")

        users = load_registered_users()

        if user_id not in users:
            return jsonify({
                'success': False,
                'message': '등록되지 않은 사용자입니다.'
            }), 404

        # 파일 삭제
        deleted_files = []

        if face_name:
            # 특정 얼굴만 삭제 - 하지만 실제로는 해당 사용자의 모든 얼굴 삭제 (Java 백엔드 호환)
            logger.info(f"특정 얼굴 삭제 요청이지만 해당 사용자의 모든 얼굴을 삭제합니다: {face_name}")
            for existing_face_name, face_info in users[user_id].items():
                filepath = face_info.get('filepath')
                if filepath and os.path.exists(filepath):
                    try:
                        os.remove(filepath)
                        deleted_files.append(filepath)
                        logger.info(f"파일 삭제 성공: {filepath}")
                    except Exception as e:
                        logger.error(f"파일 삭제 실패: {filepath}, 오류: {e}")

            # 사용자 정보에서 제거
            del users[user_id]
            logger.info(f"사용자의 모든 얼굴 삭제 완료: user_id={user_id}")
        else:
            # 모든 얼굴 삭제
            for face_name_item, face_info in users[user_id].items():
                filepath = face_info.get('filepath')
                if filepath and os.path.exists(filepath):
                    try:
                        os.remove(filepath)
                        deleted_files.append(filepath)
                        logger.info(f"파일 삭제 성공: {filepath}")
                    except Exception as e:
                        logger.error(f"파일 삭제 실패: {filepath}, 오류: {e}")

            # 사용자 정보에서 제거
            del users[user_id]

        save_registered_users(users)

        logger.info(f"얼굴 삭제 완료: user_id={user_id}, 삭제된 파일 수={len(deleted_files)}")

        return jsonify({
            'success': True,
            'message': '얼굴 삭제가 완료되었습니다.',
            'deleted_files': deleted_files
        })

    except Exception as e:
        logger.error(f"얼굴 삭제 중 오류: {e}")
        return jsonify({
            'success': False,
            'message': f'얼굴 삭제 중 오류가 발생했습니다: {str(e)}'
        }), 500


@app.route('/api/face/list', methods=['GET'])
def list_faces():
    """등록된 얼굴 목록 조회"""
    try:
        users = load_registered_users()

        result = []
        for user_id, faces in users.items():
            for face_name, face_info in faces.items():
                result.append({
                    'user_id': user_id,
                    'face_name': face_name,
                    'registered_at': face_info.get('registered_at'),
                    'file_exists': os.path.exists(face_info.get('filepath', ''))
                })

        logger.info(f"등록된 얼굴 목록 조회: {len(result)}개")

        return jsonify({
            'success': True,
            'faces': result
        })

    except Exception as e:
        logger.error(f"얼굴 목록 조회 중 오류: {e}")
        return jsonify({
            'success': False,
            'message': f'얼굴 목록 조회 중 오류가 발생했습니다: {str(e)}'
        }), 500


@app.route('/health', methods=['GET'])
def health_check():
    """헬스 체크"""
    return jsonify({
        'status': 'healthy',
        'timestamp': datetime.datetime.now().isoformat(),
        'faces_dir': FACES_DIR,
        'faces_dir_exists': os.path.exists(FACES_DIR)
    })


if __name__ == '__main__':
    logging.info(f"Flask DeepFace 서비스 시작 - 얼굴 이미지 디렉토리: {FACES_DIR}")
    app.run(host='0.0.0.0', port=5000, debug=True)


# --------------------------------------------
# 7. 상담 내용 요약 및 키워드 추출 API (/summarize-counseling)
# --------------------------------------------
@app.route('/summarize-counseling', methods=['POST'])
def summarize_counseling():
    data = request.get_json()
    messages = data.get('messages', [])  # 상담 메시지 목록

    if not messages:
        return jsonify({"error": "상담 메시지가 제공되지 않았습니다."}), 400

    # Llama 모델에 전달할 대화 형식 구성
    conversation_text = ""
    for msg in messages:
        sender = "사용자" if msg.get('sender') == 'USER' else "심리스"
        content = msg.get('messageContent', '')
        conversation_text += f"{sender}: {content}\n"

    system_prompt = """
    당신은 심리 상담 내용을 분석하고 요약하는 전문가입니다.
    주어진 상담 대화 내용을 바탕으로 다음 두 가지를 수행해야 합니다:
    1. 상담 내용을 2~3문장으로 간결하게 요약합니다.
    2. 상담 내용에서 가장 두드러지는 감정 또는 주제 키워드 3개를 추출합니다. (예: 스트레스, 불안, 관계, 자아성찰, 행복 등)

    응답은 반드시 아래 JSON 형식으로만 제공해야 합니다. 어떠한 추가 설명이나 마크다운 코드 블록(```json)도 포함하지 마세요.

    {
      "summaryContent": "상담 내용 요약",
      "extractedKeywords": ["키워드1", "키워드2", "키워드3"]
    }
    """

    messages_for_llama = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": conversation_text}
    ]

    try:
        print(f"DEBUG: Summarizing counseling with Llama: {conversation_text[:100]}...")

        response = llama_model.create_chat_completion(
            messages=messages_for_llama,
            max_tokens=512,
            temperature=0.7,
            top_p=0.9,
            stream=False,
        )
        ai_response = response['choices'][0]['message']['content']

        print(f"DEBUG: Llama raw response for counseling summary: {ai_response}")

        if not ai_response:
            print("Llama 응답이 비어있습니다.")
            return jsonify({"error": "AI 모델 응답이 비어있습니다."}), 500

        clean_response_text = ai_response.strip()
        # 마크다운 코드 블록 제거 (```json ... ```)
        if clean_response_text.startswith('```json'):
            clean_response_text = clean_response_text.lstrip('```json').rstrip('```')
        elif clean_response_text.startswith('```'):
            clean_response_text = clean_response_text.lstrip('```').rstrip('```')

        parsed_summary = json.loads(clean_response_text)

        return jsonify(parsed_summary), 200

    except json.JSONDecodeError as e:
        print(f"상담 요약 JSON 파싱 오류: {e}")
        print(f"원본 응답 텍스트: {ai_response}")
        return jsonify({"error": f"AI 모델 응답 파싱 실패: {e}"}), 500
    except Exception as e:
        print(f"상담 요약 AI 모델 호출 중 알 수 없는 오류 발생: {e}")
        return jsonify({"error": f"상담 요약 중 오류 발생: {e}"}), 500


# --------------------------------------------
# 8. 감정 관리 일일 행운 메시지 API
# --------------------------------------------

# 감정 키워드 정의
EMOTION_KEYWORDS = [
    "감정 관리", "스트레스", "불안", "관계", "자아성찰",
    "행복", "우울", "분노", "슬픔", "성장", "가족", "직장"
]

# 사용자별 선택된 키워드 저장소 (메모리 기반)
user_selected_keywords = {}

# 일일 메시지 저장소 (메모리 기반, 서버 재시작 시 초기화)
daily_messages = {}


def generate_daily_emotion_message(user_id, emotion_keyword):
    """특정 감정 키워드에 대한 일일 행운 메시지 생성"""
    try:
        # API 키 확인
        if not os.getenv('OPENAI_API_KEY'):
            return get_default_emotion_message(emotion_keyword)

        system_prompt = f"""
        당신은 전문 심리 상담사이자 감정 관리 전문가입니다.

        키워드: {emotion_keyword}

        이 키워드와 관련된 따뜻하고 희망적인 일일 행운 메시지를 생성해주세요.

        요구사항:
        1. 1-2문장으로 구성
        2. 한국어로 작성
        3. 긍정적이고 격려적인 톤
        4. 구체적이고 실용적인 조언 포함
        5. 사용자의 감정 상태를 개선할 수 있는 내용

        응답은 오직 행운 메시지만 포함해야 하며, 다른 설명은 포함하지 마세요.
        """

        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"{emotion_keyword}와 관련된 오늘의 행운 메시지를 생성해주세요."}
            ],
            max_tokens=150,
            temperature=0.8,
            top_p=0.9
        )

        message = response.choices[0].message.content.strip()
        logging.info(f"생성된 감정 메시지 ({emotion_keyword}): {message}")
        return message
    except openai.RateLimitError as rl_err:
        headers = getattr(getattr(rl_err, 'response', None), 'headers', {}) or {}
        retry_after = headers.get('Retry-After')
        logging.error(f"일일 메시지 429 RateLimitError: retry_after={retry_after}, headers={dict(headers)}")
        return get_default_emotion_message(emotion_keyword)
    except openai.APIStatusError as api_status_err:
        headers = getattr(api_status_err.response, 'headers', {}) if getattr(api_status_err, 'response', None) else {}
        if getattr(api_status_err, 'status_code', None) == 429:
            retry_after = headers.get('Retry-After')
            logging.error(f"일일 메시지 429 APIStatusError: retry_after={retry_after}, headers={dict(headers)}")
        else:
            logging.error(f"일일 메시지 APIStatusError: 상태 {getattr(api_status_err, 'status_code', '?')}, headers={dict(headers)}")
        return get_default_emotion_message(emotion_keyword)
    except Exception as e:
        logging.error(f"감정 메시지 생성 실패: {e}")
        return get_default_emotion_message(emotion_keyword)


def get_default_emotion_message(emotion_keyword):
    """기본 감정 메시지 반환"""
    default_messages = {
        "감정 관리": "오늘 하루도 당신의 감정을 소중히 여기며, 마음의 평화를 찾아보세요.",
        "스트레스": "스트레스는 성장의 증거입니다. 오늘도 한 걸음씩 차근차근 나아가세요.",
        "불안": "불안한 마음도 잠시뿐입니다. 당신은 충분히 강합니다.",
        "관계": "진정한 관계는 서로를 이해하는 것에서 시작됩니다. 오늘도 따뜻한 마음으로 대화해보세요.",
        "자아성찰": "자신을 돌아보는 시간은 가장 소중한 투자입니다. 오늘도 당신을 더 깊이 알아가세요.",
        "행복": "작은 기쁨들이 모여 큰 행복이 됩니다. 오늘도 주변의 아름다움을 발견해보세요.",
        "우울": "구름이 지나가면 햇살이 비춥니다. 오늘도 희망을 잃지 마세요.",
        "분노": "분노는 자연스러운 감정입니다. 하지만 그것에 지배되지 마세요.",
        "슬픔": "슬픔도 시간이 지나면 추억이 됩니다. 오늘도 힘내세요.",
        "성장": "매일 조금씩 성장하는 당신이 자랑스럽습니다. 오늘도 새로운 도전을 해보세요.",
        "가족": "가족은 당신의 가장 큰 힘입니다. 오늘도 사랑을 나누어보세요.",
        "직장": "당신의 노력이 빛나는 하루가 되길 바랍니다. 오늘도 최선을 다해보세요."
    }
    return default_messages.get(emotion_keyword, "오늘 하루도 행운이 가득하시길 바랍니다.")


@app.route('/api/emotion/save-keywords', methods=['POST'])
def save_user_keywords():
    """사용자 선택 키워드 저장 API"""
    try:
        data = request.get_json()
        user_id = data.get('user_id')
        keywords = data.get('keywords', [])

        if not user_id:
            return jsonify({
                'success': False,
                'message': '사용자 ID가 필요합니다.'
            }), 400

        if not keywords:
            return jsonify({
                'success': False,
                'message': '선택된 키워드가 없습니다.'
            }), 400

        # 선택된 키워드 저장
        user_selected_keywords[user_id] = keywords

        logging.info(f"사용자 키워드 저장 완료: {user_id}, 키워드: {keywords}")

        return jsonify({
            'success': True,
            'message': '키워드가 저장되었습니다.',
            'data': {
                'user_id': user_id,
                'keywords': keywords,
                'saved_at': datetime.datetime.now().isoformat()
            }
        })

    except Exception as e:
        logging.error(f"키워드 저장 실패: {e}")
        return jsonify({
            'success': False,
            'message': f'키워드 저장 중 오류가 발생했습니다: {str(e)}'
        }), 500


@app.route('/api/emotion/daily-message', methods=['POST'])
def get_daily_emotion_message():
    """일일 감정 행운 메시지 생성 API"""
    try:
        data = request.get_json()
        user_id = data.get('user_id')

        if not user_id:
            return jsonify({
                'success': False,
                'message': '사용자 ID가 필요합니다.'
            }), 400

        # 오늘 날짜 확인
        today = datetime.datetime.now().strftime('%Y-%m-%d')

        # 테스트를 위해 하루 한 번 제한 임시 해제
        # if user_id in daily_messages and daily_messages[user_id].get('date') == today:
        #     return jsonify({
        #         'success': True,
        #         'message': '오늘 이미 메시지를 받았습니다.',
        #         'data': daily_messages[user_id]
        #     })

        # 사용자가 선택한 키워드 확인
        user_keywords = user_selected_keywords.get(user_id, [])

        if not user_keywords:
            return jsonify({
                'success': False,
                'message': '선택된 키워드가 없습니다. 마이페이지에서 키워드를 선택해주세요.'
            }), 400

        # 선택된 키워드 중 랜덤 선택
        selected_keyword = np.random.choice(user_keywords)

        # AI로 메시지 생성
        generated_message = generate_daily_emotion_message(user_id, selected_keyword)

        # 메시지 저장
        message_data = {
            'date': today,
            'keyword': selected_keyword,
            'message': generated_message,
            'generated_at': datetime.datetime.now().isoformat()
        }

        daily_messages[user_id] = message_data

        logging.info(f"일일 감정 메시지 생성 완료: {user_id}, 키워드: {selected_keyword}")

        return jsonify({
            'success': True,
            'message': '일일 감정 메시지가 생성되었습니다.',
            'data': message_data
        })

    except Exception as e:
        logging.error(f"일일 감정 메시지 생성 실패: {e}")
        return jsonify({
            'success': False,
            'message': f'메시지 생성 중 오류가 발생했습니다: {str(e)}'
        }), 500


@app.route('/api/emotion/keywords', methods=['GET'])
def get_emotion_keywords():
    """사용 가능한 감정 키워드 목록 반환"""
    try:
        return jsonify({
            'success': True,
            'data': {
                'keywords': EMOTION_KEYWORDS,
                'total_count': len(EMOTION_KEYWORDS)
            }
        })

    except Exception as e:
        logging.error(f"키워드 목록 조회 실패: {e}")
        return jsonify({
            'success': False,
            'message': f'키워드 목록 조회 중 오류가 발생했습니다: {str(e)}'
        }), 500


@app.route('/api/emotion/user-keywords/<user_id>', methods=['GET'])
def get_user_keywords(user_id):
    """사용자가 선택한 키워드 조회"""
    try:
        user_keywords = user_selected_keywords.get(user_id, [])

        return jsonify({
            'success': True,
            'data': {
                'user_id': user_id,
                'keywords': user_keywords
            }
        })

    except Exception as e:
        logging.error(f"사용자 키워드 조회 실패: {e}")
        return jsonify({
            'success': False,
            'message': f'사용자 키워드 조회 중 오류가 발생했습니다: {str(e)}'
        }), 500


# --------------------------------------------
# 8. 서버 실행
# --------------------------------------------
if __name__ == '__main__':
    logging.info(f"Flask DeepFace 서비스 시작 - 얼굴 이미지 디렉토리: {FACES_DIR}")
    app.run(host='0.0.0.0', port=5000, debug=True)


@app.route('/api/face/login', methods=['POST'])
def face_login():
    """페이스 로그인"""
    try:
        data = request.get_json()
        image_data = data.get('image_data')

        logger.info("페이스 로그인 요청")

        if not image_data:
            return jsonify({
                'success': False,
                'message': '이미지 데이터가 필요합니다.'
            }), 400

        # Base64 이미지 변환
        image = base64_to_image(image_data)
        if image is None:
            return jsonify({
                'success': False,
                'message': '이미지 데이터 처리에 실패했습니다.'
            }), 400

        # 임시 파일로 저장
        temp_filepath = os.path.join(FACES_DIR, f"temp_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg")
        cv2.imwrite(temp_filepath, image)

        # 등록된 사용자들과 비교
        users = load_registered_users()
        best_match = None
        best_distance = float('inf')

        logger.info(f"등록된 사용자 수: {len(users)}")

        for user_id, faces in users.items():
            for face_name, face_info in faces.items():
                registered_filepath = face_info.get('filepath')

                if not registered_filepath or not os.path.exists(registered_filepath):
                    logger.warning(f"등록된 이미지 파일이 존재하지 않음: {registered_filepath}")
                    continue

                try:
                    is_match, distance = compare_faces(temp_filepath, registered_filepath)

                    if is_match and distance < best_distance:
                        best_match = user_id
                        best_distance = distance
                        logger.info(f"매칭 발견: user_id={user_id}, distance={distance:.4f}")

                except Exception as e:
                    logger.warning(f"사용자 {user_id} 얼굴 비교 중 오류: {e}")
                    continue

        # 임시 파일 삭제
        try:
            os.remove(temp_filepath)
        except:
            pass

        if best_match:
            logger.info(f"페이스 로그인 성공: user_id={best_match}, distance={best_distance:.4f}")
            return jsonify({
                'success': True,
                'message': '페이스 로그인 성공',
                'userId': best_match,
                'userName': best_match,
                'accessToken': f"face_token_{best_match}",
                'distance': best_distance
            })
        else:
            logger.warning("페이스 로그인 실패: 매칭되는 사용자 없음")
            return jsonify({
                'success': False,
                'message': '등록되지 않은 얼굴입니다. 먼저 페이스 등록을 해주세요.',
                'userId': None,
                'userName': None,
                'accessToken': None
            })

    except Exception as e:
        logger.error(f"페이스 로그인 중 오류: {e}")
        return jsonify({
            'success': False,
            'message': f'페이스 로그인 중 오류가 발생했습니다: {str(e)}',
            'userId': None,
            'userName': None,
            'accessToken': None
        }), 500