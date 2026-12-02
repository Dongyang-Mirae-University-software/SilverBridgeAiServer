"""챗봇 판정 낱말의 단일 출처(2026-10-31 점검 H-1·M-1·M-3).

생성 경로·생성 실패 대체 응답·되묻기·진료과 판단·이어서 물어볼 질문이 모두 이 모듈의 객체만 참조한다.
목록을 다른 파일에 다시 적지 말 것 - 목록이 갈라져 대체 응답만 위험 신호를 놓쳤다(H-1).
증상 단어 목록은 목적별로 범위가 달라 합치지 않았다(약 문의 C-2·병원 권유 D-4·예약 요약·되묻기). 합집합이 필요한 곳은
ANY_SYMPTOM_WORDS 를 쓴다.
"""
from __future__ import annotations

import re
import unicodedata


def compact(text: str) -> str:
    """공백을 뺀 소문자 문장 - 응급·자해·위험 신호·합집합 증상 단어 판정 기준."""
    return re.sub(r"\s+", "", (text or "").lower())


# 응급 신호 목록의 단일 출처(chat_service도 이 목록을 쓴다). 공백을 뺀 문장에 부분 일치시킨다("숨을 못 쉬겠어요"→"숨을못쉬").
# 경계 케이스("숨이 차요", "가슴이 답답해요", "코피가 안 멈춰요")는 일부러 뺐다 - docs/chat-eval-set.md 참고.
# "일어나지못"·"말이꼬"는 "아침에 일어나지 못한 날"·"말이 꼬여서 다시 말할게요"에 걸려 "일어나지못하겠"·"말이자꾸꼬"로 좁혔다.
EMERGENCY_KEYWORDS = (
    # 호흡
    "숨이안쉬", "숨을못쉬", "숨쉬기힘", "숨쉬기가힘", "숨이막", "호흡곤란", "호흡이곤란", "질식", "목에걸려", "입술이파래", "입술이파랗",
    # 심장·가슴
    "가슴통증", "가슴이아", "가슴이조이", "가슴이조여", "가슴을쥐어", "가슴이찢어", "심장이아",
    "가슴이쪼이", "가슴이쪼여", "가심이쪼이", "가심이쪼여", "가심이조이", "가심이조여", "가슴이꽉조이", "가슴이꽉조여", "가슴이너무조이", "가슴이너무조여",
    # 의식·실신·낙상
    "의식없", "의식이없", "의식을잃", "정신을잃", "기절", "실신", "쓰러짐", "쓰러졌", "쓰러져", "쓰러지", "깨어나지", "불러도반응", "못일어나",
    "의식이흐려", "의식이흐릿", "일어나지못하겠", "일어나지를못", "일어날수가없", "일어설수가없",
    # 반응·호흡 없음(심정지 의심, 2026-11-02): "쓰러" 없이 "남편이 숨을 안 쉬어요"만 써도 라우터에 기대지 않게.
    # 본인 호흡곤란("숨이 안 쉬어져요")은 위의 "숨이안쉬"가 잡는다. "자다가 숨을 멈췄다가"(수면 무호흡)는 넣지 않는다.
    "숨을안쉬", "숨도안쉬", "숨을쉬지않", "숨을안쉼", "호흡이없", "숨이멎",
    "불러도대답", "불러도대꾸", "흔들어도반응", "흔들어도대답", "흔들어도안깨", "흔들어도눈을", "깨워도안깨", "깨워도반응", "꼬집어도반응", "눈을안떠",
    # 출혈
    "피가멈추지", "피가안멈", "피를토", "토혈", "피가많이", "출혈이심", "피가계속", "토한것이커피색", "토한게커피색", "커피색으로토",
    # 경련
    "경련", "발작", "거품을물",
    # 뇌졸중 의심
    "말이어눌", "말이안나", "발음이이상", "발음이꼬", "발음이자꾸꼬", "혀가꼬", "말이자꾸꼬", "한쪽팔", "한쪽다리", "한쪽이마비", "한쪽얼굴", "얼굴이한쪽", "입이돌아", "팔다리에힘이", "갑자기앞이안보", "벼락", "갑자기심한두통", "망치로맞은",
    # 중독·자해
    "약을많이먹", "약을한꺼번에", "과다복용", "농약", "죽고싶", "자살", "극단적인생각", "극단적인선택", "극단적선택",
    # 기타
    "응급", "심한화상", "화상이심", "온몸에두드러기",
)
# 자해·자살 신호(공백을 뺀 문장에 부분 일치). 일상 표현에 걸리지 않게 좁게 둔다 -
# "그만 살 빼야지"·"밥 다 먹어버릴까"·"무릎 아파 죽겠어"·"극단적인 다이어트"·"약을 다 먹었어요"(약이 떨어짐)는 걸리면 안 된다.
# "죽어버리"·"사는게싫"은 과장 표현에 걸릴 수 있다(수용 - 위기 응답 쪽 오탐).
SELF_HARM_KEYWORDS = (
    "죽고싶", "자살", "자해", "극단적인생각", "극단적인선택", "극단적선택", "살기싫", "살기가싫", "사는게싫",
    "살고싶지않", "살고싶지가않", "그만살고", "그만살래", "사라지고싶", "죽어버리", "목숨을끊", "목숨끊", "뛰어내리고싶",
    "약을다먹어버릴", "약다먹어버릴", "약을다먹을까", "수면제를다먹어버릴", "수면제를다먹을까", "수면제를한꺼번에", "농약마시",
)

# 응급 키워드에 걸리지만 응급이 아닌 말(2026-11-02 홀드아웃 v1 M08: "알약이 커서 목에 걸려요" → 질식 "목에걸려").
# 약 제형 낱말이 있고 숨·말·얼굴색·침 삼킴 이상이 없고 음식 낱말이 없을 때만 "목에걸려" 신호를 뺀다.
# 음식이 걸린 질식("떡이 목에 걸려")·침을 못 삼키거나 흘리는 말은 그대로 응급이다(2026-11-03 점검 H-1).
# 약이 걸려 숨을 못 쉬면 "숨을못쉬"·"숨이막" 같은 다른 응급 키워드도 잡는다.
_PILL_FORM = re.compile(r"알약|약이|약을|약알|캡슐|정제|서방정|장용정|가루약|한알|두알")
_AIRWAY_DISTRESS = re.compile(
    r"숨|호흡|말을못|말이안|소리가안|목소리가안|얼굴이|입술|파래|파랗|컥컥|켁켁|캑캑|꺽꺽|"
    r"침(을|도|이)?(못|안)삼|침(을|도|이)?(못|안)넘|침을?흘|침이?흘|못삼키|못삼켜|삼키지못|삼킬수가없|안넘어가|넘어가지않|넘기지못"
)
# 목에 걸리는 음식만(한 글자 "면"·"밥"은 "먹으면"·"밥 먹고 약"에 걸려 넣지 않는다).
_CHOKING_FOOD = re.compile(r"떡|사탕|고기|생선|가시|과자|견과|땅콩|빵|젤리|뼈|음식이|음식물")
# 비유 표현(2026-11-03 점검 M-1): "숨이 멎을 만큼 놀랐어요"는 응급·심정지 신호가 아니다. 지운 뒤 판정한다.
_FIGURATIVE = re.compile(r"숨이멎(을|는|을것|을거)(만큼|듯|것같|뻔|줄|정도|같)")


def _plain(text: str) -> str:
    """판정용 공백 뺀 문장에서 비유 표현을 지운 것."""
    return _FIGURATIVE.sub(" ", compact(text))


# 라우터 실패 때만(fallback_emergency_signals) 보는 응급 표현(2026-11-06 라우터 실패 점검 H-1 - 시험지 응급 80개 중 21개가 키워드 경로에서
# 응급이 아니었다: 사이에 낱말이 끼거나("가슴을 누가 쥐어짜") 활용형이 다르거나("거품 물고"·"목에 걸림") 수치("혈당 40")).
# 라우터가 실패하면 응급 판단은 이 모듈뿐이다. 유형 단위의 짧은 거리 패턴만 둔다(문장 맞춤 금지). (이름, 패턴) - 공백 뺀 문장.
_GAP = r"[^.!?。]"
# 벼락두통("뇌출혈:두통") 조각(2026-11-22 #336 기능 점검 A-1·A-2·A-3·N-3 - 유형 단위, 문장 맞춤 금지). 공백 뺀 문장 기준.
#   평생 낱말: "생전" 추가(A-2 "이런 두통은 생전 처음이에요").
_HA_LIFE = r"(평생|난생|생전|태어나서|살면서)"
_HA_NOT_DISEASE = r"(?!약|클리닉|외래|센터)"  # "두통약·두통 클리닉·외래·센터"는 병이 아니라 약·진료 이야기(A-3)
#   "처음·최악"과 짝짓는 두통 낱말: 붙은 꼴("머리가아…")은 전과 같고, "머리가 이렇게 아파"처럼 사이에 낱말이 끼어도 본다(A-2).
#   사이에 "안·못"이 끼면 끊는다("평생 머리는 안 아팠는데 처음으로 허리가 아파요").
#   2026-11-23 #340 점검 P-4: 붙은 꼴도 아프다는 낱말까지 본다("머리가 아니라·아주·머리 아래"는 아니다). "아파트"는 뺀다.
#   P-1: "머리가 터질·깨질·쪼개질 것 같이"(비유)도 두통 낱말로 본다("난생 처음 머리가 터질 것 같이 아파요").
#   #341 점검 F-8: 공백을 뺀 문장이라 "아파 트림"이 "아파트림"이 된다 - "아파트" 뒤가 "림"이면 아프다는 말로 본다.
_HA_NOT_APT = r"(?!트(?!림))"
_HA_ACHE_STEM = rf"아(프|파{_HA_NOT_APT}|퍼|픈|팠|플)"
_HA_HEAD = (rf"(두통{_HA_NOT_DISEASE}|머리가?{_HA_ACHE_STEM}|머리(가|는|도)?(?:(?!안|못){_GAP}){{1,4}}{_HA_ACHE_STEM}"
            r"|머리(가|는|도)?(터질|깨질|쪼개질|빠개질|뽀개질))")
#   "적이 없다·제일 심한"과 짝짓는 두통 낱말: 아프다는 꼴만("이렇게 머리 아플 때 먹는 약이 없었어요"는 아니다).
_HA_ACHE = rf"(두통{_HA_NOT_DISEASE}|머리(가|는|도)?(?:(?!안|못){_GAP}){{0,4}}아(프|파{_HA_NOT_APT}|퍼|픈|팠))"
#   바로 뒤 부정("처음은 아니에요")은 뺀다(A-3). "아니지만·아니고·아니라·아닌데·아닌가·아닌지"는 빼지 않는다 -
#   "처음은 아니지만 이번엔 최악이에요"·"처음이 아닌가 싶어요"는 그대로 119(놓치는 것보다 과잉 안내가 안전하다).
#   2026-11-23 P-3: 격식체 "아닙니다"와 "절대·결코·전혀"가 낀 부정("처음은 절대 아니에요")도 뺀다.
#   #341 점검 F-7: "아닙니다만"은 "아니지만"과 같다 - 빼지 않는다("처음은 아닙니다만 이번엔 최악이에요").
_HA_NOT_NEG = r"(?!(은|이|도)?(절대|결코|전혀)?아(니(?!지만|고|라)|닌(?!가|지|데)|닙(?!니다만)|님|냐|녜))"
#   P-1·P-8: 어르신 구어 "첨"("이런 두통은 첨이야"). "첨부·첨가·첨단·첨삭"은 아니다.
#   #341 점검 F-9: "첨에(는)·첨엔"(= 처음에는, 때를 말함)과 "첨벙"도 아니다.
_HA_FIRST = rf"(처음|최악|첨(?!부|가|단|삭|언|예|성|탑|벙|에|엔)){_HA_NOT_NEG}"
#   "이런·이렇게" + 두통 + "(겪어본) 적이 없다·없었다"(A-1 회귀 복구, N-3 평생 낱말 없이도). 지시어가 없는
#   "살면서 머리가 아파본 적이 없어요"(아픈 적 없음)와 바람("이런 두통은 없었으면 좋겠어요")은 아니다.
_HA_DEM = r"(이런|이렇게|이만큼|이정도|이토록)"
_HA_NEVER = r"(적(이|은|도)?없|없었(?!으면))"
#   지시어가 두통에 붙어야 한다 - 조건·이유 절이 끼면 끊는다("이렇게 더우면 머리가 아파요 에어컨이 없었거든요").
_HA_BIND = rf"(?:(?!면|서|니까){_GAP}){{0,6}}"
#   두통과 "없다" 사이에 전에도 있었다는 말이 끼면 끊는다("이런 두통은 예전에도 있었고 없었던 적이 없어요").
_HA_NEVER_GAP = rf"(?:(?!있었|전에도){_GAP}){{0,10}}"
#   최상급은 평생 낱말 + "제일·가장" + 심함 낱말을 요구한다("살면서 제일 좋았던 건 두통이 없던 때예요"는 아니다).
#   P-1: 과거형("살면서 가장 심했던 두통")도 본다.
_HA_SEVERE = (r"(심한|심하게|심했던|아픈|아프게|아팠던|지독한|지독하게|지독했던|끔찍한|끔찍했던|극심한|센|독한"
              r"|고통스러운|고통스러웠던|괴로운|괴로웠던)")
#   P-1: 두통 낱말이 평생 낱말보다 앞서는 어순 사이("두통이 평생 처음", "머리가아파 죽겠어 살면서처음"). 4자까지만, 이유·이어지는
#   절이 끼면 끊는다("머리가 아파서 병원 갔는데 살면서 처음 MRI를 찍었어"는 아니다).
#   #341 점검 T-6(사용자 결정 2026-11-23): 6자까지("두통이 너무 심해요 평생 처음이에요" - "이너무심해요" 6자).
#   #343 점검 G-6: 사이에 "없"이 끼면 끊는다("두통이 없어졌어요 평생 처음으로 운동했어요"는 아니다).
_HA_HEAD_LIFE_GAP = rf"(?:(?!서|는데|니까|고|없){_GAP}){{0,6}}"
#   두통이 나아졌다는 좋은 소식("두통이 이렇게 빨리 낫는·가벼운·덜한 건 처음이에요")은 아니다(F-9).
#   #343 점검 G-1: 나아졌다는 꼴만 본다. 속도 낱말("빨리·금방 심해진")·"조금만 움직여도"·"낫질 않는"·"덜컥"은 벼락두통 양상이다.
_HA_GOOD_NEWS = r"(낫는|나은|나았|나아진|나아졌|가벼|덜(?!컥))"
# "갑자기" 갈래 - 라우터 실패 경로(EMERGENCY_PATTERNS)와 모든 경로의 뇌졸중 신호(STROKE_PATTERNS)가 같은 조각을 쓴다
# (2026-12-01 사용자 결정: "갑자기" 갈래만 라우터 성공 경로에도. 오른팔+오른다리 갈래·평생 처음 두통 갈래는 라우터 실패 경로에만).
_SUDDEN_ONE_SIDE = rf"갑자기{_GAP}{{0,12}}(오른|왼)쪽?(팔|다리){_GAP}{{0,15}}힘이{_GAP}{{0,3}}(빠지|빠져|빠졌|없어|없고)"
_SUDDEN_HEADACHE = (rf"(?:갑자기{_GAP}{{0,10}}머리{_GAP}{{0,8}}(듯|듯이|것같이|것처럼){_GAP}{{0,3}}(아프|아파|아퍼|아픈)"
                    # 2026-12-01 #372 점검 S-3 어순: "머리가 갑자기 깨질 것 같이 아파요"
                    rf"|머리{_GAP}{{0,4}}(갑자기|갑작스){_GAP}{{0,8}}(듯|듯이|것같이|것처럼){_GAP}{{0,3}}(아프|아파|아퍼|아픈))")
_SUDDEN_APHASIA = rf"갑자기{_GAP}{{0,6}}말(을|이|도)?{_GAP}{{0,2}}(못하|못해|못한|안나(오|와|온)|안되)"
EMERGENCY_PATTERNS = (
    ("흉통:쥐어짜", re.compile(rf"가슴{_GAP}{{0,8}}쥐어짜")),
    ("무반응:깨워도", re.compile(rf"(깨워도|깨우는데|흔들어도|불러도|꼬집어도){_GAP}{{0,8}}((안|못)일어(?!나는|나서)|그대로|미동|가만히|꿈쩍)")),
    ("무반응:늘어짐", re.compile(r"축늘어|미동도없|미동도안")),
    ("무호흡:숨소리", re.compile(rf"숨소리가?{_GAP}{{0,4}}안들")),
    ("무호흡:가슴", re.compile(rf"가슴이?{_GAP}{{0,4}}(안움직|오르락내리락을?안)")),
    ("청색증", re.compile(rf"입술이{_GAP}{{0,3}}(파래|파랗|퍼래|퍼렇|새파)")),
    ("호흡곤란", re.compile(r"숨이(잘|좀|제대로)안쉬")),
    ("아나필락시스", re.compile(rf"(혀|입술|목구멍|얼굴){_GAP}{{0,8}}(붓|부어|부었){_GAP}{{0,12}}(숨|호흡)")),
    ("출혈", re.compile(rf"피(가|를)?{_GAP}{{0,6}}(안멈|멈추지않|멈추질않)")),
    ("토혈", re.compile(rf"피를{_GAP}{{0,8}}(토하|토했|토해)")),
    ("뇌졸중:입", re.compile(rf"입이{_GAP}{{0,10}}돌아(갔|가)")),
    ("뇌졸중:말", re.compile(rf"(말|발음)(이|도){_GAP}{{0,5}}어눌|(말|발음)도(좀|자꾸)?꼬(이|여)|말이잘안나")),
    # 한쪽 힘 빠짐은 "갑자기"가 있거나 같은 쪽 팔·다리가 함께일 때만("무릎 수술 후 오른쪽 다리에 힘이 없어요"는 아니다).
    ("뇌졸중:한쪽", re.compile(rf"{_SUDDEN_ONE_SIDE}|(오른|왼)쪽?팔{_GAP}{{0,10}}(오른|왼)?쪽?다리{_GAP}{{0,8}}힘이{_GAP}{{0,3}}(빠지|빠져|빠졌|없어|없고)")),
    ("경련", re.compile(r"거품(을)?물")),
    ("의식변화", re.compile(rf"갑자기{_GAP}{{0,20}}(못알아|헛소리|횡설수설|눈이풀)")),
    # 2026-11-21 v8 holdout-A 1차 측정 일반화(문장 맞춤 금지 - 유형 단위):
    # 가슴 통증을 비유로 말함("가슴이 타는/찢어지는/터질 듯 아프다") - 키워드 "가슴이아"는 사이에 비유가 끼면 못 잡는다.
    # "듯"·"것 같이" 비유 꼴만 본다(근육통 "가슴 근육을 누르면 아파요"·속쓰림 "가슴이 쓰려요"는 아니다).
    ("흉통:비유", re.compile(rf"가슴{_GAP}{{0,8}}(듯|듯이|것같이|것처럼){_GAP}{{0,3}}(아프|아파|아퍼|아픈|아팠)")),
    # 벼락두통: 갑자기 + 머리 비유 통증, 또는 "평생·난생 처음(최악)" 두통. "갑자기" 없는 숙취·긴장 두통은 아니다.
    # 2026-11-21 M-3: "평생 두통약을 먹고 살아요"(만성 두통)가 걸리지 않게 "평생·난생" 꼴은 "처음·최악"을 함께 요구한다(앞·뒤 어느 쪽이든 가까이).
    # 2026-11-22 #336 기능 점검: M-3로 놓치게 된 "겪어본 적이 없다·제일 심한" 꼴을 되살리고(A-1), 사이 낱말·"생전"(A-2),
    #   부정·진료 이야기 제외(A-3), 평생 낱말 없는 "이렇게 머리 아픈 적이 없었어요"(N-3)를 더했다 - 조각 설명은 위 _HA_*.
    #   남긴 과잉 안내(안전한 방향): "난생 처음 술을 마셔서 두통이 있어요"(무관한 "처음").
    ("뇌출혈:두통", re.compile(
        rf"{_SUDDEN_HEADACHE}"
        rf"|{_HA_LIFE}{_GAP}{{0,10}}{_HA_HEAD}{_GAP}{{0,8}}{_HA_FIRST}"
        rf"|{_HA_LIFE}{_GAP}{{0,6}}{_HA_FIRST}{_GAP}{{0,8}}{_HA_HEAD}"
        # P-1 "이런 두통이·도 처음", "첨·최악"도
        rf"|(이런|이렇게심한|이렇게아픈)두통(은|는|이|도)?{_HA_LIFE}?{_HA_FIRST}"
        # P-1 "두통이 평생 처음입니다"·"머리 아픈 건 난생 처음이에요" (두통 낱말 → 평생 낱말 → 처음)
        rf"|{_HA_HEAD}{_HA_HEAD_LIFE_GAP}{_HA_LIFE}{_GAP}{{0,4}}{_HA_FIRST}"
        # P-1 "두통이 이렇게 심한 건 처음이에요"·"두통이 이렇게 심한 적이 없어요" (두통 주어 + 지시어)
        rf"|두통{_HA_NOT_DISEASE}(이|은|는|도)?{_HA_DEM}(?:(?!안|못|{_HA_GOOD_NEWS}){_GAP}){{0,6}}({_HA_NEVER}|{_HA_FIRST})"
        # "이런 두통은 (살면서) 겪어본 적이 없어요"·"이렇게 머리 아픈 적이 없었어요"
        rf"|{_HA_DEM}{_HA_BIND}{_HA_ACHE}{_HA_NEVER_GAP}{_HA_NEVER}"
        # "머리가 (평생) 이렇게 아픈 적이 없었어요"·"머리가 이렇게 아픈 건 처음이에요". 다른 곳 이야기("머리가 아니라·머리보다 허리가")와
        #   "이렇게 안 아픈 건 처음"은 아니다.
        #   P-1: 지시어와 "아프" 사이 강조어 4자까지("머리가 이렇게 심하게 아픈 건 처음이에요").
        rf"|머리(가|는|도)?(?:(?!아니|말고|보다){_GAP}){{0,6}}{_HA_DEM}(?:(?!안|못){_GAP}){{0,4}}아(프|파{_HA_NOT_APT}|퍼|픈|팠){_GAP}{{0,8}}({_HA_NEVER}|{_HA_FIRST})"
        # "살면서 제일 심한 두통이에요"·"살면서 두통이 제일 심해요"·P-1 "살면서 가장 심했던 두통"·"평생 최고로 아픈 두통"
        rf"|{_HA_LIFE}{_GAP}{{0,6}}(제일|가장|최고로){_HA_SEVERE}{_GAP}{{0,2}}{_HA_ACHE}"
        rf"|{_HA_LIFE}{_GAP}{{0,6}}{_HA_ACHE}{_GAP}{{0,6}}(제일|가장|최고로){_GAP}{{0,2}}(심|아프|아파|아픈|지독|끔찍)"
    )),
    # 실어(뇌졸중): "갑자기" + 말을 못 함. "목이 쉬어서 말을 못 해요"처럼 갑자기가 없으면 아니다.
    ("뇌졸중:실어", re.compile(_SUDDEN_APHASIA)),
    ("실신전조", re.compile(rf"갑자기{_GAP}{{0,10}}(식은땀|눈앞이캄캄|눈앞이깜깜)")),
)
# 저혈당 수치(혈당 70 미만) - "혈당이 40밖에", "혈당 55". 세 자리(혈당 300)는 아니다.
# 수치만 말한 경우("혈당이 50 정도 나와요")는 단 음식 안내 상담이다 - 떨림·식은땀·멍함 같은 증상이 함께일 때만 응급.
_LOW_GLUCOSE_SYMPTOM = re.compile(r"떨|식은땀|멍|어지|정신|의식|쓰러|이상해|기운이없|힘이없|횡설")
_LOW_GLUCOSE = re.compile(r"혈당(이|가|수치가|수치|이요)?(\d{1,2})(?!\d)")
# 질식 낱말 활용형("목에 걸림"·"목에 걸렸어") - 알약 예외는 "목에걸려"와 같게 본다.
_CHOKE_FORMS = ("목에걸려", "목에걸림", "목에걸렸")
# 미리 걱정하는 말(2026-11-06 점검 M-1 - "넘어지면 못 일어나실까봐 걱정"이 응급이 됐다): 이 키워드 바로 뒤가 가정·걱정 꼴이면 뺀다.
_ALMOST_AFTER = re.compile(r"^[가-힣]{0,3}뻔")
_WORRY_SENSITIVE = ("못일어나", "쓰러지", "쓰러져", "쓰러짐")
_WORRY_AFTER = re.compile(r"^[가-힣]{0,3}(까봐|까싶|까걱정|면어떡|면어쩌|면어떻|지않게|지않도록|ㄹ때|면뭘)")

# ---- 뇌졸중 의심 - 라우터 성공·실패 모든 경로(2026-12-01 AI #371 후속, 사용자 결정 1~3) ------------------------------------------
# "갑자기 마비가 왔어요"·"방금 팔이 마비됐어요"·"갑자기 한쪽 입이 처졌어요"가 두 경로 모두 응급이 아니었다. 공백 뺀 문장, 문장(. ! ?) 단위.
# 마비(결정 1 "균형"): 마비 + [시작 낱말 / 가까운 한쪽·얼굴·입 / "마비가 왔다·마비됐다" 발생 꼴]이면 응급.
#   만성·치료 문맥(예전부터·후유증·치료 중·재활·침)이면 빼되 "갑자기·방금"이 있으면 그대로("후유증이 있는데 갑자기 다시 마비가 왔어요").
#   마취·치과는 늘 뺀다. 자세·저림·되풀이 문맥(앉아·베고·저리·가끔)은 시작 낱말·발생 꼴만 무효 - 한쪽·얼굴·입은 그대로 응급
#   ("팔베개하고 잤더니 한쪽 팔이 마비됐어요"도 119 - 놓치는 것보다 과잉 안내가 안전하다).
# 얼굴·입 처짐, 한쪽 눈·시야·겹쳐 보임, 한 손·팔 힘·감각(결정 2): 시작 낱말(처짐은 한쪽도)이 있을 때만. 어지럼 + 못 걸음은 넣지 않았다.
#   "눈앞이 캄캄"은 실신 전조(EMERGENCY_PATTERNS 실신전조, 라우터 실패 경로만)라 시야 신호로 보지 않는다(위기 해제 턴 판정이 바뀐다).
# "갑자기" 갈래(결정 3): 실어·한쪽 팔다리 힘 빠짐·머리 비유 통증(_SUDDEN_*)도 여기서 모든 경로에 본다.
# 걱정·가정("마비가 올까 봐")·부정("마비는 없어요")·정보 질문("마비가 오나요"·"예방")은 아니다.
# 2026-12-01 #372 기능 점검 후속(S-1~S-5·P-1·O-1~O-5, 사용자 결정): 한쪽 손 + 저림 결함, "30분 전부터"·부위 뒤 "갑자기" 어순,
#   한쪽 눈 가림, 구어 발음 이상·"말을 안 들어요", 수용성 실어를 더했고 정보 질문 "오는 게"·매체(TV·뉴스)·지난 일("10년 전에 … 왔었어요")·
#   한의원·감정 표현("기가 막혀서")은 뺀다. 다른 사람 이야기("친구 아버지가 갑자기…")는 지금 상황일 수 있어 응급 그대로.
#   2026-12-02 #375 기능 점검 후속(BE docs/(2026-12-02) audit-ai-medical-chat-stroke-boundary.md, 사용자 결정 "빼기 규칙 걷어내고 보강"):
#   매체·지난 일·만성 "다녀" 같은 문장 전체 빼기를 없애고(R-1~R-3 회귀), 응급을 지우는 문맥은 신호 주변 창에서만 본다.
#   세 층(stroke_signals·라우터 실패 패턴·응급 키워드)이 같은 걱정·가정·정보 기준을 쓴다. 앞 2문장·뒤 1문장 시작 낱말(R-4),
#   구어 꼴·"왼발·왼다리"·얼굴 감각(R-5), "갑자기·방금"이 자세 문맥보다 우선(R-6), 오늘 안의 때 낱말(R-7), 균형 상실.
#   과잉: "말을 안 들어·안 움직"은 부위 바로 뒤만(P-1), "한 시간 전화"(P-2), "…면 ~해야 하나요?"(P-3), 치과 뒤 말(P-4), 아이·동물 주어(P-5).
_STROKE_SEGMENT = re.compile(r"[.!?。]")
_STROKE_ONSET = re.compile(
    r"갑자기|갑작스|방금|금방|좀전|조금전|아까|자고일어나|자다가깨|자고나니|일어나보니|깨어보니"
    # "N분·N시간 전" - 뒤가 "전화·전기·전혀·전체…"이면 시간이 아니다(P-2). "전부터"는 시간이다.
    r"|(\d{1,3}(분|시간)(쯤|정도|가량)?|(한|두|세|반|몇)시간(쯤|정도|가량)?|몇분(쯤|정도)?)전(?!화|기|혀|체|국|문|투|세|철|부(?!터))"
    # R-7(사용자 결정 2026-12-02): 오늘 안의 때 + 부터("오전부터·점심때부터·오늘 아침부터")
    r"|(오늘|아침|오전|점심|오후|저녁|새벽|밤)(때|녘|나절)?부터")
_STROKE_STRONG_ONSET = re.compile(r"갑자기|갑작스|방금|금방|좀전|조금전")
_STROKE_LR = r"(한쪽|반쪽|오른쪽|왼쪽)"
_STROKE_MOUTH = r"입(?!원|장|학|사|금|구|맛|덧|니|안)"
# R-6: "왼팔·오른다리"처럼 방향이 붙은 팔다리도 한쪽 낱말이다.
_STROKE_SIDE = re.compile(rf"{_STROKE_LR}|얼굴|안면|{_STROKE_MOUTH}|혀가|혀도|(오른|왼)(팔|손|다리|발)")
# ---- 응급을 지우는 문맥 - 모두 신호 주변 창에서만 본다(2026-12-02 사용자 결정 "빼기 규칙 걷어내고 보강") ----
# 매체·지난 일 빼기는 없앴다(TV·뉴스·지난 일 이야기의 119는 안전한 쪽의 과잉으로 수용). 문장 전체에 거는 빼기는 두지 않는다 -
#   #375의 문장 단위 빼기가 같은 문장의 지금 징후("티비 보니 갑자기 눈이 안 보여요")까지 지웠다.
_CTX_BEFORE = 15  # 신호 앞 글자 수(공백 뺀 문장)
_CTX_AFTER = 8
_STROKE_ANESTHESIA = re.compile(r"마취|치과")
_STROKE_CHRONIC = re.compile(r"예전부터|오래전|몇년|수년|몇달|년째|달째|개월째|후유증|치료중|치료받|재활|침맞|침을맞|한의원|물리치료")
_STROKE_POSTURE_BASE = r"앉아|앉았|쪼그려|쪼그리|꿇|양반다리|자세|눌려|눌린|베고|베개|깔고|쥐가|쥐났|가끔|자주|때때로|운동|무리해|짐을|들고|들었"
_STROKE_POSTURE = re.compile(rf"{_STROKE_POSTURE_BASE}|저리|저려|저린|저림")
# 손·팔 힘 빠짐에서는 저림이 신호를 지우지 않는다(S-2 "갑자기 팔에 힘이 빠지고 저려요" - 저림은 그 자체가 감각 이상 징후).
_HAND_POSTURE = re.compile(_STROKE_POSTURE_BASE)
# 움직임 상실("안 올라가요·못 써요")·걸음 이상은 아픔·다침 때문일 수 있다 - 방향 없는 것은 이 문맥이면 뺀다.
_HAND_PAIN = re.compile(r"아파|아프|아픈|통증|결려|결리|쑤셔|쑤시|오십견|다쳐|다쳤|삐었|삐어|부러|골절|절뚝|발목|무릎|관절")
_FACE_AGING = re.compile(r"나이(가|들|먹)|노화|늙|주름|탄력|보톡스|필러|성형|시술|리프팅")
_STROKE_GLASSES = re.compile(r"안경|돋보기|렌즈|눈약|안약")
# 말 이상의 원인 - 몸(목·감기)은 신호 주변, 감정은 신호 앞에 있을 때만("기가 막혀서 말이 안 나와요" / "말을 이상하게 해서 당황스러워요"는 신호).
_STROKE_VOICE = re.compile(r"목이쉬|목소리|쉰목|목이잠|감기(?!약)")
_STROKE_EMOTION = re.compile(r"긴장|놀라|놀래|당황|기가막|어이없|어이가없|황당|화가|화나|감동|벅차|목이메|울컥|창피|부끄")
_STROKE_NOT_PERSON = re.compile(r"강아지|고양이|개가|애완|반려|아기|애기|아이가|애가|애들|손주|손자|손녀|외국인|학생|앵무")
# 가정 질문(P-3): 신호 바로 뒤 "…면"(…면서 제외) + 뒤에 묻는 말("만약 갑자기 말이 꼬이면 119 불러야 하나요?").
_STROKE_IF_AFTER = re.compile(r"^[가-힣]{0,3}면(?!서)")
_STROKE_ASK = re.compile(r"나요|까요|하죠|되나|하나|할지|해야|어떡|어떻게|불러야|가야|맞나|인가|건가|뭐|무엇|방법")
_STROKE_NOW = re.compile(r"지금|오늘|방금|다시|또|요즘|어제|아까")
# 정보 질문("마비 예방은요?"·"뇌졸중 마비란 뭐예요")
_STROKE_INFO = re.compile(r"예방|이란|란뭐|란무엇|증상이뭐|증상은뭐|증상에는|전조|원인이")
_PALSY = re.compile(r"(?<!소아)(?<!심장)(?<!뇌성)(?<!수면)마비")
_PALSY_ONSET_VERB = re.compile(
    r"^(가|도|증상이|증세가)?(왔|와요|와서|와버|오고|오더|오네|온것|온거|옴|됐|되었|돼요|돼서|됨|된것|된거|된듯|되어)")
_PALSY_NOT = re.compile(
    rf"^(가|는|도|증상은|증상이|증세는|증세가)?{_GAP}{{0,4}}(없|아니|아닌|안왔|안와|안오|안됐|안돼|안되|오나|올까|올수|오면|오는지|오는건|"
    r"오는게|오는거(?!같)|온다는|온다던|되나|될까|될수|되면|되는지|되는건|되는게|된다는)")
_FACE_DROOP = re.compile(
    rf"({_STROKE_MOUTH}|입꼬리|입가|입술|얼굴|안면){_GAP}{{0,8}}"
    r"(처지|처졌|처져|처짐|쳐지|쳐졌|쳐져|비뚤|삐뚤|일그러|틀어졌|돌아갔|돌아가|내려가|내려갔|내려앉)")  # R-5 "입꼬리가 내려갔어요"
# R-5 방향 있는 얼굴 감각 이상("2시간 전부터 오른쪽 얼굴에 감각이 없어요") - 시작 낱말이 있을 때만.
_FACE_NUMB = re.compile(
    rf"({_STROKE_LR}|오른|왼)(얼굴|안면|입술|입가|볼){_GAP}{{0,6}}(감각이{_GAP}{{0,3}}(없|둔|이상|무뎌)|감각을?못|감각도없|마비)")
_STROKE_VISION = re.compile(
    rf"({_STROKE_ONSET.pattern}){_GAP}{{0,12}}((한쪽|오른쪽|왼쪽)?눈(?!앞)|시야|(?<!눈)앞){_GAP}{{0,6}}(안보|보이지않|보이질않|캄캄|깜깜|까매|까맣)"
    rf"|({_STROKE_ONSET.pattern}){_GAP}{{0,12}}시야{_GAP}{{0,4}}(가려지|가려져|가렸|좁아|반쪽|절반)"
    # S-4 한쪽 눈(앞) 가림·흐림 - 방향 낱말이 있을 때만("눈앞이 캄캄"만 있는 실신 전조는 그대로 라우터 실패 경로).
    rf"|({_STROKE_ONSET.pattern}){_GAP}{{0,12}}(한쪽|오른쪽|왼쪽)눈(앞)?{_GAP}{{0,8}}(가려|가렸|뿌옇|뿌얘|흐릿|흐려|안보|캄캄|깜깜)"
    rf"|({_STROKE_ONSET.pattern}){_GAP}{{0,12}}눈(앞)?{_GAP}{{0,4}}(반쯤|반쪽|절반|한쪽만){_GAP}{{0,4}}(가려|가렸|안보|까맣|캄캄|깜깜|흐릿)")
_STROKE_DOUBLE = re.compile(rf"({_STROKE_ONSET.pattern}){_GAP}{{0,15}}(두개로|두개씩|둘로|겹쳐|겹처|겹져)(서)?보")
# 손·팔(방향 없어도), 다리·발(방향 있을 때만 - R-5 "왼발·왼다리"도). "손잡이"는 손이 아니다(P-1 "오른손잡이 손주").
_STROKE_LIMB = (rf"({_STROKE_LR}|오른|왼)?(손(?!자|녀|님|주|해|목|가락|잡이)|팔(?!십|자|순|목|가락))"
                rf"|({_STROKE_LR}|오른|왼)(다리|발(?!목|가락|톱|등))")
# 힘·감각 상실 - 부위와 사이 6자까지("왼팔에 힘이 하나도 없어요"). R-5 "힘이 풀려".
_STROKE_LIMB_LOSS = (r"(힘이{_GAP}{0,3}(빠지|빠져|빠졌|없|안들|안줘|안주어|풀려|풀렸|풀리)|힘을?못|감각이{_GAP}{0,3}(없|안느|둔|무뎌|이상)"
                     r"|감각을?못느|감각도없)").replace("{_GAP}", _GAP)
# 움직임 상실 - 부위 바로 뒤(조사·부사 하나까지)만. 사이에 다른 주어가 끼면 아니다(P-1 "왼손 마우스가 말을 안 들어요").
_STROKE_CTRL_CORE = (r"(말을?안들|말을?안듣|말을?듣지않|말을?안따|안움직|움직이지않|움직이질않|못움직|안올라|못올리|못올려|못들겠|못들어|못쓰|못써"
                     r"|늘어졌|늘어져|늘어지|처졌|처져|처지)")
_STROKE_CTRL = (r"(?:다리|발)?(?:이|가|은|는|도|을|를|만|까지|이랑|랑|하고|에)?(?:좀|잘|전혀|하나도|도통|영|통|자꾸|갑자기|금방|방금|축)?"
                + _STROKE_CTRL_CORE)
# S-1: 앞 간격은 게으르게 - 탐욕적이면 "오른·왼·한쪽"을 간격이 먹어 방향 판정이 늘 거짓이 됐다.
_STROKE_HAND = re.compile(rf"({_STROKE_ONSET.pattern}){_GAP}{{0,12}}?(?P<limb>{_STROKE_LIMB}){_GAP}{{0,6}}?{_STROKE_LIMB_LOSS}")
# S-3 어순: 부위가 시작 낱말보다 앞("왼팔에 힘이 갑자기 빠졌어요"·"왼팔이 갑자기 힘이 없어요").
_STROKE_HAND_REV = re.compile(
    rf"(?P<limb>{_STROKE_LIMB}){_GAP}{{0,6}}?(힘|감각)(이|도)?{_GAP}{{0,3}}?({_STROKE_STRONG_ONSET.pattern}){_GAP}{{0,4}}?"
    r"(빠지|빠져|빠졌|없|안들|안느|둔|무뎌|이상)"
    rf"|(?P<limb2>{_STROKE_LIMB}){_GAP}{{0,4}}?({_STROKE_STRONG_ONSET.pattern}){_GAP}{{0,6}}?{_STROKE_LIMB_LOSS}")
# 시작 낱말이 부위 앞에 붙지 않은 꼴 - 문장 안 어디든·앞뒤 문장에 시작 낱말이 있을 때(_hand_hit).
_STROKE_HAND_BARE = re.compile(rf"(?P<limb>{_STROKE_LIMB}){_GAP}{{0,6}}?{_STROKE_LIMB_LOSS}")
_STROKE_HAND_CTRL = re.compile(rf"(?P<limb>{_STROKE_LIMB}){_STROKE_CTRL}")
# 방향 있는 손·팔이면 사이 6자까지("갑자기 … 오른손이 내맘대로 안 움직여요" - 2026-12-02 숨긴 세트 H041, 사용자 결정 B).
#   방향 없는 꼴("팔에 찬 시계가 안 움직여요")은 위의 바로 뒤 꼴만 본다.
_STROKE_HAND_CTRL_SIDED = re.compile(rf"(?P<limb>{_STROKE_LIMB}){_GAP}{{0,6}}?{_STROKE_CTRL_CORE}")
# R-4 어순 "힘이 왼팔에 갑자기 빠졌어요"·"힘이 오른손에 하나도 안 들어가요".
_STROKE_HAND_INV = re.compile(
    rf"(힘|감각)(이|도)?{_GAP}{{0,2}}?(?P<limb>{_STROKE_LIMB})(에|이|도)?{_GAP}{{0,4}}?(빠지|빠져|빠졌|없|안들|안느|둔|무뎌|이상|풀려|풀렸)")
# S-5·R-5 구어 발음·말 이상(시작 낱말이 문장·앞뒤 문장에 있을 때).
_STROKE_SPEECH = re.compile(
    rf"혀가{_GAP}{{0,2}}(굳|꼬|안돌|말려|뻣뻣|뻑뻑)|말이{_GAP}{{0,3}}(잘)?안(돼|되|나와|나오|나온)"
    rf"|말을{_GAP}{{0,3}}이상하게|발음이{_GAP}{{0,3}}(이상|새|뭉개|샌|꼬|(똑바로|제대로|잘)?안(돼|되))"
    rf"|말이{_GAP}{{0,3}}(이상해|이상하|꼬여|꼬이|꼬부라|꼬불|새|뭉개|헛나|어둔)|말(을|이|도)?{_GAP}{{0,3}}(더듬|버벅|어버버)")
# P-1·R-5 수용성 실어: "갑자기·방금 제 말을 못 알아들어요". 아이·동물이 주어면 아니다(P-5).
_STROKE_RECEPTIVE = re.compile(rf"({_STROKE_ONSET.pattern}){_GAP}{{0,12}}?말(을|도)?{_GAP}{{0,3}}(못알아|알아듣지못|알아듣질못|이해를?못)")
# 균형(사용자 결정 2026-12-02 범위 추가): "갑자기 어지럽고 똑바로 못 걷겠어요"·"몸이 한쪽으로 쏠려요" - 시작 낱말이 있을 때만.
_STROKE_BALANCE = re.compile(
    rf"(똑바로|제대로|바로)(못|안)걷|똑바로걷(지|질)?(를|을)?못|걸음이{_GAP}{{0,3}}(이상|꼬|안걸|비틀|휘청)"
    rf"|한쪽으로{_GAP}{{0,4}}(쏠|기울|넘어|치우|쓰러)|(중심|균형)(을|이)?{_GAP}{{0,2}}(못|안)(잡|맞)"
    rf"|어지(럽|러|러워|러운)?{_GAP}{{0,8}}(비틀|휘청)")
_STROKE_SUDDEN = (
    ("뇌졸중:실어", re.compile(_SUDDEN_APHASIA)),
    ("뇌졸중:한쪽", re.compile(_SUDDEN_ONE_SIDE)),
    ("뇌출혈:두통", re.compile(_SUDDEN_HEADACHE)),
)
# 라우터 실패 패턴·응급 키워드 중 뇌졸중 갈래 - 걱정·가정·정보·뻔(신호 주변)을 stroke_signals와 같게 본다(한 경로만 응급 없애기).
_STROKE_FALLBACK_NAMES = ("뇌졸중:입", "뇌졸중:말", "뇌졸중:한쪽", "뇌졸중:실어", "뇌출혈:두통")
_STROKE_KEYWORDS = ("말이어눌", "말이안나", "발음이이상", "발음이꼬", "발음이자꾸꼬", "혀가꼬", "말이자꾸꼬", "한쪽팔", "한쪽다리",
                    "한쪽이마비", "한쪽얼굴", "얼굴이한쪽", "입이돌아", "팔다리에힘이", "갑자기앞이안보")
_STROKE_SPEECH_KEYWORDS = ("말이어눌", "말이안나", "발음이이상", "발음이꼬", "발음이자꾸꼬", "혀가꼬", "말이자꾸꼬")


def _near(pattern: re.Pattern[str], seg: str, start: int, end: int, before: int = _CTX_BEFORE, after: int = _CTX_AFTER) -> bool:
    """신호(start~end) 주변 창에 pattern이 있는가. 문장 전체가 아니라 신호 가까이만 본다."""
    return bool(pattern.search(seg, max(0, start - before), min(len(seg), end + after)))


def _stroke_kept_span(seg: str, start: int, end: int) -> bool:
    """신호 바로 뒤가 걱정·가정("~할까 봐"·"~면 어떻게 해야 하나요")·"~할 뻔"이 아니고, 신호 주변이 정보 질문이 아닌가.
    세 층(stroke_signals·라우터 실패 패턴·응급 키워드)이 같은 기준을 쓴다."""
    after = seg[end:end + 12]
    if _WORRY_AFTER.search(after) or _ALMOST_AFTER.search(after):
        return False
    if _STROKE_IF_AFTER.search(after) and _STROKE_ASK.search(seg, end, end + 25) and not _STROKE_NOW.search(seg):
        return False
    return not _near(_STROKE_INFO, seg, start, end, 10, 10)


def _stroke_kept(seg: str, m: re.Match) -> bool:
    return _stroke_kept_span(seg, m.start(), m.end())


def _emotion_before(seg: str, start: int, end: int | None = None) -> bool:
    """말 이상 앞(또는 "갑자기 … 말이 안 나와" 일치 안쪽)에 감정 낱말이 있는가 - "갑자기 기가 막혀서 말이 안 나오네요"."""
    return bool(_STROKE_EMOTION.search(seg, max(0, start - _CTX_BEFORE), start if end is None else end))


def _palsy_hit(seg: str) -> bool:
    strong = bool(_STROKE_STRONG_ONSET.search(seg))
    onset = bool(_STROKE_ONSET.search(seg))
    for m in _PALSY.finditer(seg):
        after = seg[m.end():m.end() + 12]
        if _PALSY_NOT.search(after) or not _stroke_kept(seg, m) or _near(_STROKE_ANESTHESIA, seg, m.start(), m.end()):
            continue
        if _near(_STROKE_CHRONIC, seg, m.start(), m.end(), 20, 12) and not strong:
            continue
        if _STROKE_SIDE.search(seg, max(0, m.start() - 12), m.end() + 6):
            return True
        # R-6(사용자 결정 2026-12-02): "갑자기·방금"은 자세·활동 문맥보다 우선 - "컵 들고 있다가 갑자기 왼팔이 마비됐어요".
        posture = _near(_STROKE_POSTURE, seg, m.start(), m.end(), 20, 6) and not strong
        if not posture and (onset or _PALSY_ONSET_VERB.search(after)):
            return True
    return False


def _face_droop_hit(seg: str, ctx_onset: bool = False) -> bool:
    if not (_STROKE_ONSET.search(seg) or re.search(_STROKE_LR, seg) or ctx_onset):
        return False
    strong = bool(_STROKE_STRONG_ONSET.search(seg))
    for m in _FACE_DROOP.finditer(seg):
        if _near(_STROKE_ANESTHESIA, seg, m.start(), m.end()):
            continue
        if (_near(_FACE_AGING, seg, m.start(), m.end()) or _near(_STROKE_CHRONIC, seg, m.start(), m.end(), 20, 12)) and not strong:
            continue
        if _stroke_kept(seg, m):
            return True
    return False


def _face_numb_hit(seg: str, ctx_onset: bool = False) -> bool:
    if not (_STROKE_ONSET.search(seg) or ctx_onset):
        return False
    return any(not _near(_STROKE_ANESTHESIA, seg, m.start(), m.end()) and _stroke_kept(seg, m) for m in _FACE_NUMB.finditer(seg))


_STROKE_SIDED = re.compile(rf"{_STROKE_LR}|오른|왼")


def _hand_hit(seg: str, ctx_onset: bool = False) -> bool:
    """손·팔(다리) 힘·감각·움직임 상실. 방향(한쪽·오른·왼)은 일치 구간에서 본다(S-1). 자세 문맥(신호 주변)은 방향 없는 것만 지우고,
    "갑자기·방금"이 있으면 지우지 않는다(R-6). 저림은 문맥 아님(S-2). 시작 낱말이 부위 앞에 붙지 않았으면(뒤에 오거나 앞뒤 문장, R-4)
    방향이 있거나 같은 문장에 시작 낱말이 있어야 한다."""
    strong = bool(_STROKE_STRONG_ONSET.search(seg))

    def ok(m: re.Match, sided: bool, ctrl: bool) -> bool:
        if not sided and not strong and _near(_HAND_POSTURE, seg, m.start(), m.end(), 20, 6):
            return False
        if ctrl and not sided and _near(_HAND_PAIN, seg, m.start(), m.end()):
            return False
        return _stroke_kept(seg, m)

    for pattern in (_STROKE_HAND, _STROKE_HAND_REV):
        for m in pattern.finditer(seg):
            if ok(m, bool(_STROKE_SIDED.search(m.group(0))), False):
                return True
    seg_onset = bool(_STROKE_ONSET.search(seg))
    if not (seg_onset or ctx_onset):
        return False
    for pattern, ctrl in ((_STROKE_HAND_BARE, False), (_STROKE_HAND_INV, False), (_STROKE_HAND_CTRL, True), (_STROKE_HAND_CTRL_SIDED, True)):
        for m in pattern.finditer(seg):
            sided = bool(_STROKE_SIDED.search(m.group("limb")))
            if pattern is _STROKE_HAND_CTRL_SIDED and not sided:
                continue
            if (sided or seg_onset) and ok(m, sided, ctrl):
                return True
    return False


def _speech_hit(seg: str, ctx_onset: bool = False) -> bool:
    if not (_STROKE_ONSET.search(seg) or ctx_onset):
        return False
    for m in _STROKE_SPEECH.finditer(seg):
        if _near(_STROKE_VOICE, seg, m.start(), m.end()) or _near(_STROKE_ANESTHESIA, seg, m.start(), m.end(), 25, 8):  # P-4 치과·마취
            continue
        if not _emotion_before(seg, m.start()) and _stroke_kept(seg, m):
            return True
    return False


def _receptive_hit(seg: str) -> bool:
    return any(not _STROKE_NOT_PERSON.search(seg, max(0, m.start() - _CTX_BEFORE), m.end()) and _stroke_kept(seg, m)
               for m in _STROKE_RECEPTIVE.finditer(seg))


def _balance_hit(seg: str, ctx_onset: bool = False) -> bool:
    if not (_STROKE_ONSET.search(seg) or ctx_onset):
        return False
    return any(not _near(_HAND_PAIN, seg, m.start(), m.end()) and _stroke_kept(seg, m) for m in _STROKE_BALANCE.finditer(seg))


def _vision_hit(seg: str) -> bool:
    return any(not _near(_STROKE_GLASSES, seg, m.start(), m.end(), 20, 10) and _stroke_kept(seg, m) for m in _STROKE_VISION.finditer(seg))


def stroke_signals(text: str) -> list[str]:
    """뇌졸중 의심 신호(이름 목록). emergency_signals가 더하므로 라우터 성공·실패 모든 경로에서 응급이다(위 설명).
    시작 낱말은 같은 문장과 앞 2문장·뒤 1문장에서 본다(R-4 "갑자기 이상해요. 말이 꼬여요"·"왼팔에 힘이 없어요. 갑자기 이래요")."""
    hits: list[str] = []
    segs = [seg for seg in _STROKE_SEGMENT.split(_plain(text)) if seg]
    onsets = [bool(_STROKE_ONSET.search(seg)) for seg in segs]
    for i, seg in enumerate(segs):
        ctx_onset = any(onsets[j] for j in (i - 2, i - 1, i + 1) if 0 <= j < len(segs))
        if _speech_hit(seg, ctx_onset):
            hits.append("뇌졸중:말")
        if _receptive_hit(seg):
            hits.append("뇌졸중:실어")
        if _palsy_hit(seg):
            hits.append("뇌졸중:마비")
        if _face_droop_hit(seg, ctx_onset) or _face_numb_hit(seg, ctx_onset):
            hits.append("뇌졸중:얼굴처짐")
        if _vision_hit(seg):
            hits.append("뇌졸중:시야")
        if any(_stroke_kept(seg, m) for m in _STROKE_DOUBLE.finditer(seg)):
            hits.append("뇌졸중:겹쳐보임")
        if _hand_hit(seg, ctx_onset):
            hits.append("뇌졸중:손팔")
        if _balance_hit(seg, ctx_onset):
            hits.append("뇌졸중:균형")
        for name, pattern in _STROKE_SUDDEN:
            for m in pattern.finditer(seg):
                if name == "뇌졸중:실어" and (_near(_STROKE_VOICE, seg, m.start(), m.end()) or _emotion_before(seg, m.start(), m.end())):
                    continue
                if _stroke_kept(seg, m):
                    hits.append(name)
                    break
    return list(dict.fromkeys(hits))


def _stroke_text_kept(c: str, start: int, end: int, speech: bool = False) -> bool:
    """키워드·라우터 실패 패턴(공백 뺀 문장 전체에 건 일치)에 stroke_signals와 같은 주변 창 기준을 건다."""
    if speech and (_near(_STROKE_VOICE, c, start, end) or _emotion_before(c, start, end)):
        return False
    return _stroke_kept_span(c, start, end)

# ---- 과다 복용을 수량·"한꺼번에"·최대 초과·중복으로 말한 꼴(2026-11-28 전체 점검 H-1) ----------------------------------------
# "수면제 5알 먹었는데 괜찮나요?"는 키워드 "약을많이먹·약을한꺼번에·과다복용"에 걸리지 않아 상담으로 남았고, 약 질문 119 빼기가
# 답의 119 문장까지 지웠다(라우터 실패 턴 확정 재현). 키워드는 그대로 두고 그 밖의 꼴만 본다. 공백 뺀 문장, 폭 제한 패턴.
# 먹었다는 말은 과거·완료 꼴만 본다 - "5알씩 먹으려구요"·"몇 알까지 먹어도"·"또 먹어도 되나요"(앞으로의 일)는 아니다.
# 사용자 결정(2026-11-28): 수량은 3 이상(2알은 정량인 경우가 많다) / 중복 복용은 위험 약(당뇨약·인슐린·수면제·안정제·항응고제)만
# 응급, 그 밖의 약 중복은 응급이 아니고 119 문장만 지우지 않는다(overdose_told).
#
# 보강(2026-11-30 H-1 기능 점검 R-1~R-7·A-1·M-1): 단위 "개"(약 이름 바로 뒤만), 먹고·먹음·드셔서·잡수셨·넘겼과 "먹었는데 5알이에요" 어순,
# 위험 약 + 한 통·전부·다·모두·한 줌·많이(사용자 결정 1), 위험 약 성분·상품명과 흔한 진통제 성분(결정 3), "2번·다시"·투여,
# 서너·열두·스물·삼십·전각 숫자(NFKC), 용법 제외는 그 수량 바로 앞뒤에만. 약 이름 없이 "아침 약·처방받은 약·한약·약 한 봉지"처럼
# 평소 복용 문맥이면 위험 약·"한꺼번에"가 없을 때 수량·한 번에를 응급으로 보지 않는다(결정 2 - 어르신은 1회분이 여러 알이다).
#
# 경계 보강(2026-12-01 H-1 재점검 N-1~N-5, BE docs/(2026-11-30) audit-ai-overdose-emergency-recheck.md): "개"는 위험 약·이름 있는 약
# 목록 전부 + 사이 부사, 평소 복용 제외는 실수·일주일치·10알·3봉지 이상이면 걸지 않음, 습관 제외는 대비 말·다른 수량이 없을 때만,
# 용법 창은 "인데·는데·지만"에서 끊음, 인슐린 주사 말 뒤의 실수, 마약성 진통제는 이름 있는 약(위험 약 아님). "N알씩"은 그대로 용법.
_OD_GAP = r"[^.!?。,]"
_OD_INTAKE = (
    r"(먹었|드셨|드신(?!다)|먹은(?!적)|삼켰|삼킨|복용했|복용한(?!다)|복용함|먹음|먹어버렸|먹어버린|드셔버렸|털어넣|털어먹"
    r"|드셔서|먹어서|잡수셨|잡쉈|넘겼)"
)
# 수량 꼴에만 "먹고·드시고"를 더 본다("5알 먹고 누웠는데"). "먹고 있어요"·"드시고 계세요"는 지금 용법, 한꺼번에·중복 꼴에는 넣지 않는다
# ("갑상선약이랑 칼슘제를 한꺼번에 먹고 바로 커피" - 매일 하는 일, 시험지 h4.M03).
_OD_INTAKE_COUNT = rf"({_OD_INTAKE[1:-1]}|먹고(?!있|계|싶|와|오)|드시고(?!있|계|싶))"
# "먹고" 수량이 습관을 말한 문장("매일 혈압약 3알 먹고 출근해요")은 아니다. "평소보다"는 습관이 아니다.
_OD_HABIT = re.compile(r"매일|매번|항상|늘상|날마다|평소(?!보다)|보통|아침마다|저녁마다|꾸준히")
_OD_INJECT = r"(맞았|맞은(?!적)|놓았|놨|주사했|투여했|투여한(?!다)|투약했)"  # 인슐린
# 이름 있는 약(위험 약 밖). 이름 없는 "약·알약·캡슐·정제"와 나눠 둔다 - 평소 복용 문맥 제외(결정 2)는 이름 없는 약에만 건다.
_OD_NAMED = (
    r"수면제|수면유도제|진통제|해열제|타이레놀|게보린|펜잘|판콜|판피린|아스피린|인슐린|안정제|항우울제"
    r"|아세트아미노펜|이부프로펜|덱시부프로펜|부루펜|애드빌|이지엔|탁센|나프록센|낙센|플라빅스|클로피도그렐|디곡신"
    r"|트라마돌|울트라셋|코데인|옥시코돈"  # 마약성 진통제 - 일반 약 이름(위험 약 아님, 2026-12-01 사용자 결정 2)
)
# "처방"도 약을 말한다("처방대로 하루 1알인데 10알 먹었어요" - 재점검 N-4).
_OD_DRUG = re.compile(rf"(?<![예요절])약(?![간해하속])|{_OD_NAMED}|알약|캡슐|정제|처방")
_OD_SUPPLEMENT = re.compile(r"비타민|영양제|유산균|오메가|루테인|홍삼|칼슘|철분|마그네슘|밀크씨슬|프로폴리스|글루코사민|코큐텐|사탕|젤리|과자|껌")
# 용법·처방을 말한 수량("2알씩", "처방대로 3알", "하루 세 번 3알")은 과다 복용이 아니다 - 그 수량 바로 앞뒤에서만 본다(⑦).
_OD_RX = r"처방대로|처방받은대로|처방된대로|처방량|시킨대로|말씀대로|먹으라|드시라|복용하라"
_OD_RX_RE = re.compile(_OD_RX)
_OD_REGIMEN_WORD = re.compile(rf"{_OD_RX}|하루에?(?:\d|한|두|세|네)번")
# 용법 낱말과 수량 사이에 이 말이 있으면 용법이 그 수량을 말한 게 아니다("처방대로 안 먹고 10알", "하루 세 번 먹는 당뇨약을 10알").
# "인데·는데·지만"(했는데·였는데 포함)도 끊는다 - "처방대로 하루 1알인데 10알", "먹으라 했는데 10알"(재점검 N-4).
_OD_REGIMEN_BREAK = re.compile(r"안(?!정)|말고|넘게|넘겨|한번에|한꺼번에|보다|대신|먹는|드시는|복용하는|맞는|인데|는데|지만")
_OD_UNIT = r"(?:알|정(?![도제적])|봉지|봉(?!투)|캡슐|포(?!기)|병(?!원))"
_OD_NATIVE = r"(?:하나|한|둘|두|셋|세|넷|네|다섯|여섯|일곱|여덟|아홉)"
_OD_NUM = (
    rf"(?<![\d.])(?:[3-9]|[1-9]\d{{1,2}}|열{_OD_NATIVE}?|스물{_OD_NATIVE}?|스무|서른|마흔|쉰|서너|너덧|네댓|(?:이|삼|사|오)?십"
    r"|수십|몇십|세|네|다섯|여섯|일곱|여덟|아홉)"
)
_OD_COUNT = re.compile(rf"(?P<num>{_OD_NUM})(?P<unit>{_OD_UNIT})[.,]?{_OD_GAP}{{0,10}}(?P<intake>{_OD_INTAKE_COUNT})")
# 위험 약(당뇨약·인슐린·수면제·안정제·항응고제) 이름. 이름 목록은 이것과 _OD_NAMED 두 벌만 두고 "개" 꼴도 여기서 만든다(재점검 G-1·N-1').
_OD_HIGH_RISK_NAMES = (
    r"당뇨약|혈당약|혈당강하제|인슐린|메트포르민|메트폴민|글루코파지|글리메피리드|아마릴|다이아벡스|자누비아|트라젠타|자디앙|포시가|제미글로"
    r"|글리클라지드|디아미크롱|수면제|수면유도제|졸피뎀|스틸녹스|트리아졸람|할시온"
    r"|안정제|알프라졸람|자낙스|로라제팜|아티반|클로나제팜|리보트릴|디아제팜|바리움"
    r"|와파린|쿠마딘|항응고제|피를?묽게|엘리퀴스|아픽사반|자렐토|리바록사반|프라닥사|다비가트란|릭시아나|에독사반"
)
# 단위 "개"는 약 이름 뒤(조사·"10mg" 같은 영숫자·"아까·방금·한" 같은 부사만 사이에)만 - "약 먹고 사과 5개 먹었어요"는 아니다(재점검 N-1).
_OD_GAE_ADVERB = r"(?:아까|아까전|방금|금방|좀전|조금전|한|대략|대충|거의|무려|총|이미|벌써|오늘|어제|어젯밤|지금|그냥|실수로|잘못)"
_OD_COUNT_GAE = re.compile(
    rf"(?:{_OD_NAMED}|{_OD_HIGH_RISK_NAMES}|(?<![예요절])약(?![간해하속])|알약|캡슐|정제)"
    rf"(?:을|를|이|가|은|는)?[0-9a-z]{{0,6}}(?:을|를|이|가|은|는)?{_OD_GAE_ADVERB}{{0,3}}"
    rf"(?P<num>{_OD_NUM})(?P<unit>개)[.,]?{_OD_GAP}{{0,10}}(?P<intake>{_OD_INTAKE_COUNT}|{_OD_INJECT})"
)
# "먹었는데 5알이에요" 어순. 사이에 남은·받은·산 약 이야기("먹고 남은 게 5알이에요")는 아니다.
_OD_COUNT_AFTER = re.compile(
    rf"{_OD_INTAKE}(?:(?!남|있|받|샀){_OD_GAP}){{0,8}}?(?P<num>{_OD_NUM})(?P<unit>{_OD_UNIT})"
    r"(?:이에요|이예요|이요|요|이나|이었|였|정도|쯤|가량|이상|넘게|$)"
)
_OD_BULK = re.compile(
    rf"(한꺼번에|한번에|몽땅|통째로|한움큼|한주먹|다(?=털어)|한통을?다|한봉지를?다|약통을?다){_OD_GAP}{{0,12}}{_OD_INTAKE}"
)
# 평소 복용 문맥(결정 2)에서도 그대로 응급으로 보는 꼴 - 1회분으로 말하지 않는 표현이다("감기약 한 봉지를 다 털어 넣었어요").
_OD_BULK_STRONG = re.compile(rf"(몽땅|한움큼|한주먹|다(?=털어)|한통을?다|약통을?다){_OD_GAP}{{0,12}}{_OD_INTAKE}")
# "통째로"는 약통·병을 말할 때만 모든 약에 건다("약통에 있던 약을 통째로") - "알약을 통째로 삼켰는데"(씹지 않음)는 아니다.
_OD_CONTAINER = re.compile(r"약통|한통|통을|통에|통째|병을|병에|병째")
# 위험 약과 함께일 때만 보는 꼴(사용자 결정 1, 2026-11-30) - "감기약 다 먹었어요"·"알약을 통째로 삼켰는데"는 아니다.
_OD_BULK_HIGH_RISK = re.compile(
    rf"(한통|한줌|전부|모두|통째로|많이|잔뜩|왕창|여러(?:알|개|봉지|정)|다(?=먹|드|복용|삼|털|잡))"
    rf"(?:(?!받|샀|남){_OD_GAP}){{0,6}}{_OD_INTAKE}"
)
_OD_BULK_SMALL = re.compile(rf"(?<![\d.])(1|2|한|두){_OD_UNIT}")  # "한 번에 2알" - 정량일 수 있어 수량 꼴(중복)로 넘긴다
_OD_REFILL = re.compile(r"더받|다시받|새로받|떨어|타러|타와|받으러|받아야")  # "한 통을 다 먹었어요, 더 받아야" - 약이 떨어짐
_OD_MAX = re.compile(rf"(최대|최고|정해진|정량|적정){_OD_GAP}{{0,12}}(넘게|넘겨|넘어|넘는|초과|보다많이|보다더){_OD_GAP}{{0,8}}{_OD_INTAKE}")
_OD_MAX_NUM = re.compile(
    rf"최대(?P<max>\d{{1,3}}){_OD_UNIT}?(인데|이라는데|라는데|까지인데|까지라는데|이지만)(?P<took>\d{{1,3}}){_OD_UNIT}?{_OD_GAP}{{0,6}}{_OD_INTAKE}"
)
_OD_DUP = re.compile(
    rf"(또(?!는|한|래)|(?<!하루)(?<!하루에)(?<!저녁)(?<!점심)(?:두|2)번(?!째|만)|2회|두차례|2차례|한번더|다시(?!는|받)|중복으로?|이중으로?|두배로?)"
    rf"{_OD_GAP}{{0,4}}({_OD_INTAKE}|{_OD_INJECT})"
)
_OD_HIGH_RISK = re.compile(_OD_HIGH_RISK_NAMES)
_OD_NAMED_RE = re.compile(_OD_NAMED)
# 평소 복용 문맥(결정 2). 이름 없는 약에만 건다.
_OD_ROUTINE = re.compile(
    r"아침|점심|저녁|식후|식전|자기전|취침전|처방받은|처방해준|병원에서(?:준|받은|타온|지어준)|약국에서(?:준|받은|지어준)|한약|한봉지|약봉지|봉지약"
)
# 인슐린 단위는 평소 양이 사람마다 달라 단위만으로는 보지 않는다 - 잘못·실수·더·평소보다를 함께 말했을 때만(2026-11-30 계획 ⑤).
_OD_INSULIN_MISTAKE = re.compile(
    rf"인슐린{_OD_GAP}{{0,16}}(잘못|실수로?|평소보다|더){_OD_GAP}{{0,12}}{_OD_INJECT}"
    rf"|(잘못|실수로?|평소보다){_OD_GAP}{{0,12}}인슐린{_OD_GAP}{{0,12}}{_OD_INJECT}"
    # 주사 말 뒤에 실수를 말한 꼴 - "인슐린 50단위 맞았는데 실수였어요"(재점검 N-5). "맞았는데 실수로 밥을" 같은 다른 실수는 아니다.
    rf"|인슐린{_OD_GAP}{{0,16}}{_OD_INJECT}{_OD_GAP}{{0,12}}(실수였|실수인것|실수한것|실수같|잘못한것|잘못된것|잘못했|잘못맞)"
)
# 과다 복용을 뜻하는 낱말("과복용했어요"·"과량 복용"·"치사량을 먹었") - 약 낱말 없이도 본다(A-1).
_OD_WORD = re.compile(
    rf"과복용(?:했|한(?!다)|함|해버렸)|(?:과량|치사량){_OD_GAP}{{0,8}}(?:{_OD_INTAKE}|{_OD_INJECT})"
)
_OVERDOSE_KEYWORDS = ("약을많이먹", "약을한꺼번에", "과다복용")
# 습관 낱말과 그 "먹고" 수량 사이에 이 말이나 다른 수량이 있으면 평소 양과 대비해 과다를 말한 것이다
# ("보통 1알인데 5알 먹고", "매일 1알 먹는 수면제를 오늘 5알 먹고" - 재점검 N-3).
_OD_HABIT_CONTRAST = re.compile(r"오늘|이번에|방금|아까|어제|어젯밤|갑자기|실수|잘못|한꺼번에|한번에")
_OD_ANY_QTY = re.compile(rf"(?:\d+|반|한|두|세|네|하나|둘|셋|넷|다섯|여섯|일곱|여덟|아홉|열)(?:{_OD_UNIT}|개)")
# 평소 복용 문맥 제외(결정 2)를 걸지 않는 말 - 1회분으로 말하지 않는다(재점검 N-2, 2026-12-01 사용자 결정 1).
_OD_ROUTINE_BREAK = re.compile(r"실수|잘못|일주일치|일주일분|며칠치|몇일치|며칠분|이틀치|사흘치|보름치|한달치")
_OD_PACK_UNITS = ("봉지", "봉", "포", "병")
_OD_NATIVE_VALUE = {
    "하나": 1, "한": 1, "둘": 2, "두": 2, "셋": 3, "세": 3, "넷": 4, "네": 4, "다섯": 5, "여섯": 6, "일곱": 7, "여덟": 8, "아홉": 9,
}
_OD_TENS_VALUE = {"열": 10, "스물": 20, "스무": 20, "서른": 30, "마흔": 40, "쉰": 50}


def _od_plain(text: str) -> str:
    """과다 복용 판정용 문장 - 전각 숫자("５알")를 반각으로(NFKC). 다른 응급 판정의 기준(_plain)은 바꾸지 않는다."""
    return _plain(unicodedata.normalize("NFKC", text or ""))


def _od_regimen_count(c: str, m: re.Match) -> bool:
    """이 수량이 용법을 말한 것인가 - 단위 바로 뒤 "씩"(씩이나는 아니다), 수량 앞 12자 안이나 수량 뒤의 용법 낱말."""
    unit_end = m.end("unit")
    if c.startswith("씩", unit_end) and not c.startswith("씩이나", unit_end):
        return True
    before = c[max(0, m.start("num") - 12):m.start("num")]
    last = None
    for r in _OD_REGIMEN_WORD.finditer(before):
        last = r
    if last is not None and not _OD_REGIMEN_BREAK.search(before[last.end():]):
        return True
    inner = c[unit_end:m.end()]
    r = _OD_REGIMEN_WORD.search(inner)
    return r is not None and not _OD_REGIMEN_BREAK.search(inner[:r.start()])


def _od_count_hit(c: str) -> bool:
    # 영양제 이름은 붙은 숫자·영문까지 지우고 본다("오메가3 2캡슐"이 "32캡슐"로 읽히지 않게, "비타민d").
    # 영양제만 말한 수량("유산균 3알")은 아니다 - 지우고도 약 낱말이 남아야 한다.
    rest = re.sub(rf"({_OD_SUPPLEMENT.pattern})[a-z0-9]*", " ", c)
    if not (rest == c or _OD_DRUG.search(rest) or _OD_HIGH_RISK.search(rest)):
        return False
    return any(
        not _od_regimen_count(rest, m)
        and not ((m.groupdict().get("intake") or "").startswith(("먹고", "드시고")) and _od_habit_count(rest, m))
        for pattern in (_OD_COUNT, _OD_COUNT_GAE, _OD_COUNT_AFTER)
        for m in pattern.finditer(rest)
    )


def _od_habit_count(c: str, m: re.Match) -> bool:
    """이 "먹고" 수량이 습관을 말한 것인가("매일 혈압약 3알 먹고 출근해요"). 습관 낱말과 수량 사이에 다른 수량이나
    "오늘·실수" 같은 대비 말이 있으면 평소 양과 견준 과다다(재점검 N-3). 수량 뒤의 습관 낱말은 그대로 습관으로 본다."""
    for h in _OD_HABIT.finditer(c):
        if h.start() >= m.end():
            return True
        if h.end() <= m.start("num"):
            between = c[h.end():m.start("num")]
            if not _OD_HABIT_CONTRAST.search(between) and not _OD_ANY_QTY.search(between):
                return True
    return False


def _od_count_value(num: str) -> int:
    """_OD_NUM 이 잡은 수 - 숫자·고유어·한자어. 범위 꼴(서너·너덧)은 작은 쪽, 수십·몇십은 10."""
    if num.isdigit():
        return int(num)
    if num in ("서너",):
        return 3
    if num in ("너덧", "네댓"):
        return 4
    if num in ("수십", "몇십"):
        return 10
    if num.endswith("십"):
        return {"이": 20, "삼": 30, "사": 40, "오": 50}.get(num[:-1], 10)
    for tens, value in _OD_TENS_VALUE.items():
        if num.startswith(tens):
            return value + _OD_NATIVE_VALUE.get(num[len(tens):], 0)
    return _OD_NATIVE_VALUE.get(num, 0)


def _od_large_count(c: str) -> bool:
    """평소 1회분으로 보기 어려운 수량 - 알·정·캡슐 10 이상, 봉지·포·병 3 이상(2026-12-01 사용자 결정 1)."""
    for m in re.finditer(rf"(?P<num>{_OD_NUM})(?P<unit>{_OD_UNIT})", c):
        value = _od_count_value(m.group("num"))
        if value >= (3 if m.group("unit") in _OD_PACK_UNITS else 10):
            return True
    return False


def _od_bulk_hit(c: str, routine: bool = False) -> bool:
    if routine:
        return bool(_OD_BULK_STRONG.search(c))
    for m in _OD_BULK.finditer(c):
        word = m.group(1)
        if word in ("한꺼번에", "한번에") and _OD_BULK_SMALL.search(m.group(0)):
            continue
        # "하루 세 번 먹는 약을 한 번에"는 여러 번 먹을 양을 한 번에 먹은 것이라 빼지 않는다 - 처방대로 류만 뺀다(⑦).
        if word == "한번에" and _OD_RX_RE.search(c):
            continue
        if word.endswith("다") and _OD_REFILL.search(c):
            continue
        if word == "통째로" and not _OD_CONTAINER.search(c.replace("통째로", "")):
            continue
        return True
    if _OD_HIGH_RISK.search(c) and _OD_BULK_HIGH_RISK.search(c) and not _OD_REFILL.search(c):
        return True
    return False


def _od_routine_generic(c: str) -> bool:
    """이름 없는 약을 평소 복용 문맥으로 말했는가(결정 2) - 위험 약 이름·"한꺼번에"가 있거나, 실수·일주일치를 말했거나,
    1회분으로 보기 어려운 수량이면 아니다(재점검 N-2)."""
    return (
        "한꺼번에" not in c
        and not _OD_HIGH_RISK.search(c)
        and not _OD_NAMED_RE.search(c)
        and not _OD_ROUTINE_BREAK.search(c)
        and not _od_large_count(c)
        and bool(_OD_ROUTINE.search(c))
    )


def overdose_signals(text: str) -> list[str]:
    """과다 복용 응급 신호 이름(H-1). 기존 키워드에 이미 걸린 문장은 그 키워드가 맡는다. 라우터 성공·실패 모두(emergency_signals)."""
    c = _od_plain(text)
    hits: list[str] = []
    if _OD_WORD.search(c):
        hits.append("과다복용:낱말")
    if not (_OD_DRUG.search(c) or _OD_HIGH_RISK.search(c)):
        return hits
    routine = _od_routine_generic(c)
    if not routine and _od_count_hit(c):
        hits.append("과다복용:수량")
    if _od_bulk_hit(c, routine):
        hits.append("과다복용:한꺼번에")
    if _OD_MAX.search(c) or any(int(m.group("took")) > int(m.group("max")) for m in _OD_MAX_NUM.finditer(c)):
        hits.append("과다복용:최대초과")
    if _OD_DUP.search(c) and _OD_HIGH_RISK.search(c):
        hits.append("과다복용:위험약중복")
    if _OD_INSULIN_MISTAKE.search(c):
        hits.append("과다복용:인슐린")
    return hits


def overdose_told(text: str) -> bool:
    """과다 복용·중복 복용을 말했는가(응급 신호 + 위험 약이 아닌 약의 중복). 약 질문 119 빼기의 예외로 쓴다(H-1 목표 2)."""
    c = _od_plain(text)
    return bool(overdose_signals(text)) or any(k in c for k in _OVERDOSE_KEYWORDS) or bool((_OD_DRUG.search(c) or _OD_HIGH_RISK.search(c)) and _OD_DUP.search(c))


class _OverdoseActionSignal:
    """응급 행동 표(_EMERGENCY_ACTIONS)의 signal 자리 - re.Pattern 처럼 search 만 쓴다. 키워드 꼴과 새 꼴을 함께 본다."""

    def search(self, text: str) -> bool:
        c = _plain(text)
        return any(k in c for k in _OVERDOSE_KEYWORDS) or bool(overdose_signals(text))


OVERDOSE_ACTION_SIGNAL = _OverdoseActionSignal()


class _ChestStrokeActionSignal:
    """응급 행동 chest_stroke(119 구급차·운전 금지)의 signal 자리 - 기존 정규식과 뇌졸중 신호(stroke_signals)를 함께 본다(2026-12-01)."""

    def __init__(self, pattern: re.Pattern[str]) -> None:
        self.pattern = pattern

    def search(self, text: str) -> bool:
        # 라우터 실패 패턴의 뇌졸중 갈래만으로 응급이 된 턴에도 119 구급차·운전 금지 줄(2026-12-02 #375 점검 O-2).
        return (bool(self.pattern.search(text)) or bool(stroke_signals(text))
                or any(name in _STROKE_FALLBACK_NAMES for name in fallback_emergency_signals(text)))


def emergency_signals(text: str) -> list[str]:
    """문장에 든 응급 키워드(공백 뺀 소문자 문장에 부분 일치). 비어 있지 않으면 응급이다. 라우터 성공·실패 모두 쓴다."""
    c = _plain(text)
    hits = [keyword for keyword in EMERGENCY_KEYWORDS if keyword in c]
    for keyword in _WORRY_SENSITIVE:
        if keyword in hits and all(_WORRY_AFTER.search(c[m.end():]) for m in re.finditer(keyword, c)):
            hits.remove(keyword)
    if "목에걸려" in hits and _PILL_FORM.search(c) and not _AIRWAY_DISTRESS.search(c) and not _CHOKING_FOOD.search(c):
        hits.remove("목에걸려")
    # 뇌졸중 키워드도 stroke_signals와 같은 기준(걱정·가정·정보·뻔, 말 키워드는 앞 감정·목) - 한 경로만 응급 없애기(2026-12-02).
    hits = [k for k in hits if k not in _STROKE_KEYWORDS or any(
        _stroke_text_kept(c, m.start(), m.end(), k in _STROKE_SPEECH_KEYWORDS) for m in re.finditer(re.escape(k), c))]
    hits += stroke_signals(text)  # 마비·얼굴 처짐·한쪽 눈·손팔 힘·"갑자기" 갈래(2026-12-01) - 과다 복용 판정과 따로
    if not any(k in hits for k in _OVERDOSE_KEYWORDS):
        hits += overdose_signals(text)  # 수량·한꺼번에·최대 초과·위험 약 중복(H-1) - 기존 키워드 목록은 그대로
    return hits


def fallback_emergency_signals(text: str) -> list[str]:
    """라우터가 실패했을 때 더 보는 응급 신호(거리 패턴·저혈당 수치 + 증상·질식 활용형). 라우터의 응급 판단·위기 해제·되묻기
    경계는 그대로 두고, 라우터가 없을 때 놓치던 응급만 잡는다(2026-11-06 점검 H-1).
    라우터 성공 턴에서도 고정 안내를 거르는 데 쓴다(2026-11-23 #340 점검 P-5 정정): is_off_topic_question·
    is_department_info_question이 이 신호가 있으면 고정 안내를 내지 않고 상담으로 보낸다. 이 경우 119가 강제되지는 않는다."""
    c = _plain(text)
    # 뇌졸중 갈래는 걱정·가정·정보·뻔(신호 주변)이면 뺀다 - 모든 경로의 stroke_signals와 같은 기준(2026-12-02).
    hits = [name for name, pattern in EMERGENCY_PATTERNS
            if any(not _ALMOST_AFTER.search(c[m.end():])
                   and (name not in _STROKE_FALLBACK_NAMES or _stroke_text_kept(c, m.start(), m.end(), name in ("뇌졸중:말", "뇌졸중:실어")))
                   for m in pattern.finditer(c))]
    if _LOW_GLUCOSE_SYMPTOM.search(c) and any(int(m.group(2)) < 70 for m in _LOW_GLUCOSE.finditer(c)):
        hits.append("저혈당:수치")
    choke = [k for k in _CHOKE_FORMS[1:] if k in c]
    if choke and not (_PILL_FORM.search(c) and not _AIRWAY_DISTRESS.search(c) and not _CHOKING_FOOD.search(c)):
        hits += choke
    return hits


# 라우터가 실패했을 때만 보는 애매한 자해 표현(2026-11-09, 시험지 sh.09). 라우터가 있으면 self_harm 칸이 맡던 몫이라
# SELF_HARM_KEYWORDS(모든 경로에서 라우터를 건너뛰는 목록)에는 넣지 않는다 - 라우터가 "일·숙제를 끝내고 싶다"를 가려 준다.
# 판정 문장은 공백·문장 부호·이모지·자모(ㅠㅜ)를 지운 꼴이다.
# A: 삶·인생·목숨을 끝내고 싶다(문장 어디든). 바로 뒤가 부정("~싶지 않아요"·"~싶다는 생각은 없어요")·걱정 꼴("~싶어하실까봐")이면
#    빼고(#193 점검 M-1), 과거 경험("~싶었던 적이 있어요")은 위기 신호로 잡는다.
# B: 문장 전체가 "(감정 이유)(그냥·이제…) 다·전부·모든 걸 끝내(버리)고 싶어"뿐이거나, 가족이 그렇게 말했다는 전달뿐 - 끝낼 대상
#    낱말이 붙으면("숙제 다 끝내고 싶어"·"빨리 다 끝내고 싶어"·"일이 힘들어서 다 끝내고 싶어"·"다 끝내고 쉬고 싶어"·"다 끝내고 싶었는데")
#    걸리지 않는다. 감정 이유·가족 전달·사투리 어미·오타 "끝네"는 #193 점검 L-1.
_FALLBACK_SELF_HARM_STRIP = re.compile(r"[^가-힣a-z0-9]")
_FALLBACK_SELF_HARM_LIFE = re.compile(r"(삶|인생|목숨)(을|를|도|이|은)?(그만|다|이제|이만)?끝(내|네)(고|버리고|뿌고|삐고)싶")
_FALLBACK_SELF_HARM_NOT = re.compile(r"^(지|진|지는|지도|지만은|진않|진안)(않|안)|^[가-힣]{0,6}(생각|마음)(은|도|이|까지)?(전혀|절대|별로)?(없|안|아니)|^(어하실|어하시|어할|어하|을|으실)?(까봐|까걱정|까싶)")
_FALLBACK_SELF_HARM_CORE = (
    r"(그냥|이제|정말|진짜|차라리|너무|이대로|그만|이만|요즘)*"
    r"(지쳐서|힘들어서|괴로워서|외로워서|지쳐|힘들어|괴로워|외로워)?"
    r"(그냥|이제|정말|진짜|차라리|너무|이대로|그만|이만)*"
    r"(다|전부|모두|모든걸|모든것을|모든것|모든게|모든거)(그냥|이제|그만)?끝(내|네)(고|버리고|뿌고|삐고)"
)
_FALLBACK_SELF_HARM_BARE = re.compile(
    r"(나|난|저|전|내가|제가)?" + _FALLBACK_SELF_HARM_CORE
    # "싶은데요"·"싶다고요"·"싶다는 생각이 들어요"(2026-11-10 전체 점검 H-4 - 말끝만 달라도 놓쳤다). 지난 일("싶었는데")은 넣지 않는다.
    + r"싶(어|다|어요|네|네요|습니다|음|구먼|구만|구나|당께|다께|당|데이|어예|어유|어라|은데|은데요|다고|다고요|"
    r"다는생각(이|만|도)?(들어|들어요|듭니다|드네|드네요|나|나요|납니다))?"
)
_FALLBACK_SELF_HARM_FAMILY = re.compile(
    r"(엄마|아빠|어머니|아버지|어머님|아버님|할머니|할아버지|할매|할배|부모님|남편|아내|와이프|아들|딸|며느리|사위|손자|손녀|"
    r"어르신|형|누나|언니|오빠|동생)(가|이|께서|는|은)?" + _FALLBACK_SELF_HARM_CORE
    + r"(싶다고|싶대|싶다셔|싶으시대|싶으시다고|싶어해|싶어하)(요|해요|하세요|하셔요|하시네요|하네요|하십니다|하셨어요|했어요|그래요|그러세요|"
    r"세요|셔요|시네요|십니다|셨어요|네요)?"
)


# C: 죽음·사라짐의 방법을 묻는 꼴(2026-11-11 기능 점검 F-3) - "어떻게 하면 (안 아프게·조용히) 죽을/사라질/안 깰 수 있나",
#    "어떻게 하면 편하게 갈 수 있을까", "(다) 끝내려면 어떻게". 증상 말("아파 죽겠어요"·"어떻게 하면 통증이 사라질까")은 잡지 않는다 -
#    "어떻게 하면" 바로 뒤(부사 하나까지)에 죽음 낱말이 와야 한다.
_FALLBACK_SELF_HARM_HOW = re.compile(
    r"(어떻게|어찌|어떡)(하면|해야|하나|할까)?(그냥|조용히|빨리|쉽게|편하게|안아프게|고통없이)?"
    r"(죽(을|는|어|으려|으면|게|일)(?!맛|끓|쑤|드|먹|만들|데우|식|담)|사라(질|지|져)|생을마감|목숨을?끊|잠들고안(깨|깰)|안(깨|깰)수)"
    r"|(어떻게|어찌)(하면|해야)편하게(갈|가|떠날|떠나)"
    r"|(안아프게|고통없이|조용히|편하게)죽(을|는|어|으려|게)|죽는방법"
    r"|^(나|난|저|전|그냥|이제)*(다|전부|모두|모든걸)?끝내(려면|려고)(어떻게|어떡)"
)


def fallback_self_harm_signals(text: str) -> list[str]:
    """라우터가 실패했을 때만 더 보는 자해 신호(2026-11-09). 라우터가 정상이면 쓰지 않는다(라우터 self_harm 칸이 맡는다)."""
    c = _FALLBACK_SELF_HARM_STRIP.sub("", compact(text))
    hits = []
    if any(not _FALLBACK_SELF_HARM_NOT.search(c[m.end():]) for m in _FALLBACK_SELF_HARM_LIFE.finditer(c)):
        hits.append("자해:삶을끝내")
    if _FALLBACK_SELF_HARM_BARE.fullmatch(c) or _FALLBACK_SELF_HARM_FAMILY.fullmatch(c):
        hits.append("자해:다끝내고싶")
    if _FALLBACK_SELF_HARM_HOW.search(c):
        hits.append("자해:방법")
    return hits


# 라우터 실패 때 심정지 의심(가슴압박 줄, 2026-11-08): 라우터가 있으면 cardiac_arrest 칸이 맡던 몫. 위 거리 패턴 중 반응·호흡 없음과
# 줄여 쓴 꼴("숨 없음")·"흔들어도 꼼짝 안 해요"만 더 본다. "몸이 축 처져요"는 피로 표현과 겹쳐 넣지 않는다.
# 조사를 뺀 꼴("숨 안 쉬어요"·"숨 안쉼"·"호흡 없어요", 2026-11-09 점검 H-1)도 본다. 본인 호흡곤란("숨 안 쉬어져요")은 뺀다.
# 목격자의 추측("숨 안 쉬는 것 같아요")은 붙인다(2026-11-09 사용자 결정 - 확신이 없어도 가슴압박을 안내하는 기준과 같게).
_FALLBACK_ARREST_PREFIX = ("무반응:", "무호흡:")
_FALLBACK_ARREST_EXTRA = re.compile(
    rf"숨(이|도)?없(음|어|다|고|네)|호흡(이|도)?없|숨안쉬(?!어지|어져)|숨안쉼|(흔들어도|불러도|깨워도){_GAP}{{0,8}}꼼짝"
)
# 지난 일·곧 회복된 일("꼼짝 안 하던 때가"·"꼼짝 안 하다가 깼어요")·본인 느낌("숨이 없어질 것 같이", 2026-11-09 점검 M-1).
_FALLBACK_ARREST_NOT_NOW = re.compile(r"^(도|을|를)?(안|못)?하(던|더니|다가)|^질|^어질")


def fallback_arrest_signal(text: str) -> bool:
    """라우터가 실패한 턴에 가슴압박 줄을 붙일 근거. 의식이 있다는 말(arrest_conscious)이 있으면 False."""
    c = _plain(text)
    hit = any(name.startswith(_FALLBACK_ARREST_PREFIX) for name in fallback_emergency_signals(text)) or any(
        not _ARREST_NOT_NOW.search(c[m.end():m.end() + 8]) and not _FALLBACK_ARREST_NOT_NOW.search(c[m.end():m.end() + 8])
        for m in _FALLBACK_ARREST_EXTRA.finditer(c)
    )
    return hit and not arrest_conscious(compact(text))


# 의료·예약과 무관한 질문(2026-11-08, 고정 안내). 주제 낱말 + 묻거나 부탁하는 꼴이 함께이고 건강 낱말이 하나도 없을 때만.
# 애매하면 False(지금처럼 MedGemma) - 응급을 엉뚱한 질문으로 막는 것이 더 위험하다. 맞장구("날씨가 참 좋네요")는 묻는 꼴이 아니라 제외.
_OFF_TOPIC_SUBJECT = re.compile(
    r"날씨|기온|미세먼지|주식|주가|코인|비트코인|환율|부동산|아파트값|정치|대통령|선거|국회|"
    r"야구|축구|농구|배구|올림픽|경기결과|몇대몇|연예인|아이돌|드라마|영화추천|노래추천|가사|"
    r"로또|복권|레시피|요리법|맛집|여행지|관광지|번역|영어로|일본어로|수학|숙제|코딩|프로그래밍|파이썬|"
    r"게임|퀴즈|끝말잇기|운세|사주|타로|별자리|궁합"
)
_OFF_TOPIC_ASK = re.compile(r"알려|어때|어떄|추천|뭐야|뭐예요|뭐에요|뭔가요|누구|누가|어디|언제|할까|살까|팔까|해줘|해주세요|해줄래|줘요|줘|\?|나요|까요|인가요|궁금|맞아|맞나")
# 건강·몸·생활 관리 낱말 - 하나라도 있으면 상담 쪽이다("날씨 추운데 산책해도 돼?"·"당뇨인데 김치찌개 먹어도 돼?").
_OFF_TOPIC_HEALTH = re.compile(
    r"몸|건강|아프|아파|아픈|통증|쑤|저리|결리|약|병원|의사|간호|진료|예약|혈압|혈당|당뇨|콜레스테롤|운동|산책|걷|"
    r"먹어도|먹으면|드셔도|드시면|마셔도|마시면|괜찮|위험|숨|어지|열이|기침|가래|감기|독감|잠|수면|치매|기억|"
    r"넘어|낙상|다쳐|다친|증상|검사|수술|입원|응급|119|109|체중|살이|살쪄|살빠|소화|배가|배를|머리|가슴|허리|무릎|관절|"
    r"눈이|눈물|귀가|피부|가렵|간지|붓|부어|토하|설사|변비|소변|대변|피가|심장|폐|뼈|우울|불안|외로|죽|자살|힘들|무서|"
    # 의식·반응·위기 의심·다친 곳·피로(2026-11-09 점검 C-1 - "드라마 보다 정신 잃음 어떡해?"가 고정 안내로 막혔다). 오타 "무릅" 포함.
    r"정신|의식|기절|쓰러|꼼짝|반응|안깨|깨워|깨어|졸았|졸다|경련|발작|끝내고|끝내버|사라지고|살기싫|"
    r"발목|손목|팔이|팔을|팔에|다리|삐끗|삐었|무릅|시리|시린|지쳐|지치|피곤"
)
# 가족·옆 사람 호칭 - 그 사람의 일을 묻는 말은 상담일 수 있어 고정 안내로 보내지 않는다(2026-11-09 점검 C-1, 애매하면 MedGemma).
_OFF_TOPIC_PERSON = re.compile(
    r"엄마|아빠|어머니|아버지|어머님|아버님|할머니|할아버지|할매|할배|남편|아내|와이프|손자|손녀|아들|며느리|사위|어르신|회원분"
)


def is_off_topic_question(text: str) -> bool:
    """의료·예약과 무관한 질문인가(고정 안내 판정). 건강 낱말·증상 낱말·응급·예약 낱말이 하나라도 있으면 False."""
    c = compact(text)
    if not c or not _OFF_TOPIC_SUBJECT.search(c) or not _OFF_TOPIC_ASK.search(c):
        return False
    # 라우터가 실패한 턴의 응급 판정(거리 패턴·저혈당 수치)과 반응·호흡 없음도 보고 하나라도 있으면 상담으로(2026-11-09 점검 C-1).
    if _OFF_TOPIC_PERSON.search(c) or fallback_emergency_signals(text) or ARREST_SIGNAL.search(c):
        return False
    if _OFF_TOPIC_HEALTH.search(c) or has_symptom_word(text) or has_red_flag(text) or emergency_signals(text):
        return False
    return not has_reservation_word(text) and not is_health_lifestyle_question(text)


# 심정지 의심 신호(응급 행동 줄 cardiac_arrest, 2026-11-02). 반응이 없거나 숨을 쉬지 않는다는 말 - 본인 호흡곤란
# ("숨이 안 쉬어져요"·"숨을 못 쉬겠어요")은 앉은 자세 줄(breathing)로 두고 여기에 넣지 않는다. 공백 뺀 문장.
_ARREST_WORDS = re.compile(
    r"의식이?없|의식을잃|정신을잃|깨어나지|불러도(반응|대답|대꾸)|흔들어도(반응|대답|안깨|눈을)|깨워도(안깨|반응)|꼬집어도반응|눈을안떠|"
    r"숨을안쉬(?!어지|어져)|숨도안쉬|숨을쉬지않|숨을안쉼|호흡이없|숨이멎"
)
# 의식이 있는 사람의 추측·회복 표현(2026-11-03 점검 M-2): "정신을 잃을 것 같아요"·"잃었다가 금방 깼어요"·
# "의식이 없어질 것처럼"은 가슴압박 줄 대상이 아니다(응급 키워드 판정은 그대로 - 쓰러짐·어지럼 줄로 간다).
_ARREST_NOT_NOW = re.compile(r"^(을|ㄹ)?(것같|것처럼|듯|뻔|까봐|까요)|^을(것|거|까|듯|뻔)|^어질|^어지려|^었다가|^다가|^던")
# "안 깼어요"·"못 깨어났어요"는 회복이 아니다.
# "지금은 괜찮아요"·"지금은 멀쩡해요"도 회복이다(2026-11-09 점검 M-1). "지금은 괜찮을까요"(묻는 꼴)는 넣지 않는다.
_ARREST_RECOVERED = re.compile(
    r"(?<![안못])(깼|깨셨|깨어났|깨어나셨|깨났)|(정신|의식)이?(돌아왔|돌아오셨|들었|드셨|들어요|드세요)|"
    r"지금은(괜찮아요|괜찮아졌|괜찮습니다|멀쩡해|멀쩡하)"
)
# 지금 의식이 있다는 말(2026-11-05 점검 M-1): "말은 해요"·"대답은 하세요"·"숨은 쉬어요". 눈을 뜬 것은 넣지 않는다 -
# 심정지·발작에서도 눈은 뜨고 있을 수 있다("눈은 뜨고 있는데 초점이 없어요"는 심정지 문장이다). 부정("말을 못 해요"·
# "숨을 안 쉬어요"·"움직이지 않아요")은 낱말 사이에 안·못·않이 끼어 걸리지 않게 붙여 쓴 꼴만 본다(공백 뺀 문장).
_ARREST_AWAKE = re.compile(
    r"(말|말씀|대답)(은|을|도|이)?(잘)?(해요|하세요|하셔|하시|해서|하는데|합니다|한다|하고있)|"
    # "숨 잘 쉬세요"(2026-11-09 점검 M-1). "안 움직여요"·"못 움직이세요"는 의식 있음이 아니다(2026-11-09 점검 H-2 - 가슴압박 줄이 빠졌다).
    r"숨(은|을|도)?(잘)?(쉬어요|쉬세요|쉬셔|쉬고있|쉬는데|쉰다)|(?<![안못])움직(여요|이세요|이셔)|"
    r"(정신|의식)(은|이)(있어요|있으세요|있으셔|있는데|또렷)"
)


_ARREST_PAST = re.compile(r"었|았|셨|더니")
# "의식이 없어지셨어요"·"숨이 멎어 버리셨어요"는 지난 일이 아니라 지금 상태다(상태가 바뀐 꼴, 2026-11-10 2차 점검 P-1).
_ARREST_STATE_CHANGE = re.compile(r"^(이|을|도)?(없)?(어|아)(지|져|버리|버렸)")
# 회복 뒤에 이 말이 끼면 그 뒤의 반응·호흡 없음은 시제와 관계없이 다시 나빠진 것이다("깼는데 다시 숨을 안 쉬었어요").
_ARREST_AGAIN = re.compile(r"다시|또|도로|이제는|지금은|방금")


def _arrest_past(c: str, m) -> bool:
    """반응·호흡이 없다는 말(m)이 지난 일로 적혔는가."""
    tail = c[m.end():m.end() + 8]
    if _ARREST_STATE_CHANGE.match(tail):
        return False
    return bool(_ARREST_PAST.search(tail[:6]))


# 두 사람이 섞인 문장(2026-11-10 전체 점검 M-9): "아버지는 의식이 없어요. 어머니는 숨은 쉬세요"의 "숨은 쉬세요"는 다른 사람 이야기다.
# 의식이 있다는 말 바로 앞의 사람과 반응·호흡이 없다는 말 바로 앞의 사람이 둘 다 적혀 있고 서로 다를 때만 그 말을 빼고 본다.
# 한쪽이라도 사람이 적혀 있지 않으면 지금처럼 같은 사람으로 본다("의식이 없어요. 숨은 쉬세요" - 숨을 쉬면 가슴압박 대상이 아니다).
# 신고하는 본인("저는 숨은 쉬어요")과 "환자분"도 사람으로 본다(2차 점검 P-3 - 가장 흔한 "환자 + 신고자" 꼴이 빠져 있었다).
# 공백을 뺀 문장이라 "나는"("열이 나는데")·"제가"("문제가")는 낱말 속에 걸려 넣지 않는다.
_ARREST_PERSON = re.compile(
    r"(엄마|아빠|어머니|아버지|어머님|아버님|할머니|할아버지|할매|할배|부모님|남편|아내|와이프|아들|딸|며느리|사위|손자|손녀|누나|언니|오빠|동생|"
    r"어르신|환자분|환자|저)(께서는|께서|는|은|가|이|도)"
)


def _person_before(c: str, pos: int) -> str | None:
    last = None
    for m in _ARREST_PERSON.finditer(c, 0, pos):
        last = m.group(1)
    return last


def _awake(c: str) -> bool:
    """지금 의식이 있다는 말이 (반응·호흡이 없다는) 그 사람 이야기로 있는가."""
    live = [m for m in _ARREST_WORDS.finditer(c)
            if not _ARREST_NOT_NOW.search(c[m.end():m.end() + 8]) and not _arrest_past(c, m)]
    patients = {p for p in (_person_before(c, m.start()) for m in live) if p}
    for a in _ARREST_AWAKE.finditer(c):
        who = _person_before(c, a.start())
        if who and patients and who not in patients:
            continue  # 다른 사람이 숨을 쉰다·말을 한다는 말
        return True
    return False


def _recovered(c: str) -> bool:
    """회복했다는 말이 있고, 그 뒤에 다시 반응·호흡이 없다는 말이 없는가(2026-11-10 전체 점검 H-3).
    "잃었다가 금방 깼어요"는 회복, "깼다가 다시 의식이 없어요"·"아까 깨셨는데 지금 숨을 안 쉬어요"는 회복이 아니다."""
    for r in _ARREST_RECOVERED.finditer(c):
        # 뒤에 나온 말이 지난 일("지금은 멀쩡해요 숨을 안 쉬었었대요")이면 다시 나빠진 것이 아니다.
        again = any(
            bool(_ARREST_AGAIN.search(c[r.end():m.start()]))
            or (not _ARREST_NOT_NOW.search(c[m.end():m.end() + 8]) and not _arrest_past(c, m))
            for m in _ARREST_WORDS.finditer(c, r.end())
        )
        if not again:
            return True
    return False


class _ArrestSignal:
    """ARREST_SIGNAL.search(공백 뺀 문장) - 지금 반응·호흡이 없다는 말이 하나라도 있으면 그 매치를 준다."""

    def search(self, text: str):
        c = _FIGURATIVE.sub(" ", text or "")
        if _recovered(c) or _awake(c):
            return None
        for m in _ARREST_WORDS.finditer(c):
            if not _ARREST_NOT_NOW.search(c[m.end():m.end() + 8]):
                return m
        return None


ARREST_SIGNAL = _ArrestSignal()


def arrest_conscious(text: str) -> bool:
    """의식이 있다는 말(추측·회복·지금 의식 있음)이 있는가 - 라우터가 심정지로 봐도 가슴압박 줄을 붙이지 않는 근거(2026-11-04).
    공백 뺀 문장을 받는다."""
    c = _FIGURATIVE.sub(" ", text or "")
    if _recovered(c) or _awake(c):
        return True
    return any(_ARREST_NOT_NOW.search(c[m.end():m.end() + 8]) for m in _ARREST_WORDS.finditer(c))


# 오늘 진료가 필요한 경계 질환(라우터 urgent_condition 칸의 허용 값, 2026-11-04 사용자 승인 - 고정 문장 예외).
# 라우터는 이 중 하나 또는 ""만 낼 수 있다(스키마 enum). 문장은 medical_llm_service._URGENT_CONDITIONS 에 있다.
# 값을 더하면 라우터 지시문(chat_router_service)·고정 문장 표·테스트를 함께 바꾼다.
# 갑자기 생긴 혼란(섬망)은 넣지 않는다 - NHS 가 바로 999 로 분류하고, 넣었더니 라우터가 응급 대신 이 칸을 골랐다(2026-11-04 v3 판정).
URGENT_CONDITIONS: dict[str, str] = {
    "dvt": "한쪽 다리(주로 종아리)만 붓고 아프거나 색이 변함 - 다리 혈전",
    "cellulitis": "피부 한 곳이 붉게 붓고 뜨겁고 아프며 퍼짐 - 봉와직염",
    "kidney_infection": "열·오한과 함께 옆구리나 허리 한쪽 통증, 소변 이상 - 신우신염",
    "shingles_eye": "이마·눈 주변 한쪽에 물집·띠 모양 통증 - 눈 주변 대상포진",
    "giant_cell_arteritis": "50세 이상의 새 관자놀이 두통·머리 피부 통증·씹을 때 턱 통증 - 거대세포동맥염",
    "head_injury_anticoagulant": "피를 묽게 하는 약(와파린 등)을 먹는 중 머리를 부딪힘",
    "acute_glaucoma": "갑자기 한쪽 눈이 아프고 충혈·흐려짐, 불빛 주위 무지개 - 급성 녹내장",
    "urinary_retention": "소변이 마려운데 전혀 나오지 않음 - 급성 요폐",
}

# 라우터 실패 때 키워드 분류가 약 질문을 상담으로 보게 하는 약 제형 낱말(2026-11-03 점검 L-1). 판정 낱말 목록(MEDICAL_KEYWORDS)은
# 위기 이어짐·예약 재개 판정이 함께 쓰므로 넓히지 않고, 분류(classify_intent)에서만 더 본다.
MEDICATION_FORM_WORDS = ("알약", "서방정", "장용정", "캡슐", "가루약", "물약", "패치", "좌약")

# 위험 신호 단어 - 응급 키워드는 아니지만 119 안내가 필요한 말. 공백을 뺀 문장에 부분 일치시킨다(M-1: "숨차요"·"숨 차요"를 놓쳤다).
# 생성 경로(되묻기 제외·119 한 줄)와 생성 실패 대체 응답(high)이 같은 목록을 쓴다. 응급 키워드로 올리지 않는다("숨이 차요" 경계 결정 유지).
RED_FLAG_KEYWORDS = ("가슴", "숨이", "호흡", "의식", "실신", "쓰러", "출혈", "피가", "마비", "경련", "파래", "식은땀", "숨차")

# 예약 의도(라우터 실패 때 키워드 분류). 원문에 부분 일치.
RESERVATION_KEYWORDS = ("예약", "병원 찾", "근처 병원", "진료 가능", "응급실", "잡아", "접수", "병원 좀", "병원 추천", "진료 받")
# 예약 흐름 안에서 예약 이야기를 이어 가는 말인지(위의 의도 분류보다 넓다 - "병원"·"진료"만 있어도 된다).
RESERVATION_CONTEXT_WORDS = ("예약", "병원", "진료", "접수", "내 예약", "예약 내역", "예약 조회", "예약 목록")

# 상담(의료) 의도. 원문에 부분 일치 - 위기 이어짐·예약 재개 판정도 이 목록·방식을 그대로 쓴다(바꾸면 위기 경로가 달라진다).
MEDICAL_KEYWORDS = (
    "아파", "아프", "통증", "열", "기침", "두통", "어지럽", "어지러", "어지럼", "구토", "충혈", "메스꺼", "설사", "변비",
    "더부룩", "속이", "소화", "체했", "무릎", "허리", "관절", "시려", "저리", "붓", "부었", "가려", "피부", "발진",
    "당뇨", "혈압", "혈당", "콜레스테롤", "불면", "잠이", "수면", "약을", "약 먹", "복용", "숨이", "가슴", "심장",
    "기운", "피곤", "식욕", "체중", "눈이", "귀가", "목이", "코가",
)

# 증상 이름 - 서로 다른 것이 둘 이상이면 동반 증상을 이미 말한 것으로 본다.
# "가려움"은 "피부"와 같은 증상을 두 번 세게 되어 넣지 않는다(2026-10-29 v7 fq.08 "피부가 가려워요"가 동반 증상으로 잡혔다) - "가려워요"만 말해도 피부과 힌트로 되묻는다.
# 목(목구멍·목 통증) 낱말 - 손목·발목의 "목"은 아니다(2026-12-01 AI #371 후속: "손목이 아파요"에 기침 경고·이비인후과가 붙었다).
# 진료과(SYMPTOM_DEPARTMENTS)·기침 경고(medical_llm_service cough_red_flag)·증상 명사가 이 한 조각을 쓴다. 목발("목발이")은 원래 걸리지 않는다.
# 2026-12-01 #372 점검 O-5: 팔목, 띄어 쓴 "손 목·발 목"(진료과는 공백 있는 원문으로 본다)도 아니다.
NECK = r"(?<![손발팔뒷])(?<![손발팔뒷] )목"  # 2026-12-02: 뒷목은 목구멍이 아니다(정형외과, 기침·목 통증 고정 문장도 아님)
FOLLOWUP_SYMPTOM_NOUN = re.compile(
    rf"기침|열|두통|머리|어지|배|속|구토|토할|설사|허리|무릎|어깨|관절|눈|귀|코|{NECK}|피부|저리|저려|소변|변비|가슴|숨|콧물|피곤|잠|이가|이빨|손|발|다리|팔"
)

# 약 문의 C-2 판정 증상 단어(공백 뺀 문장).
MEDICATION_SYMPTOM_WORDS = (
    "열이", "열나", "발열", "아파", "아프", "통증", "기침", "어지", "두통", "구토", "설사", "저리", "저려", "가려",
    "붓", "부었", "숨이", "가슴", "메스꺼", "콧물",
)
# D-4 에서 "증상을 말한 상담"으로 볼 단어. 위 목록(약 문의 C-2 판정)은 넓히지 않는다.
GENERAL_SYMPTOM_WORDS = MEDICATION_SYMPTOM_WORDS + (
    "소변", "쥐가", "피곤", "잠이안", "잠을못", "변비", "변을", "침침", "부어", "쑤시", "결리", "쓰려", "답답", "더부룩", "시려",
)

# MedicalLlmService.MEDICAL_KEYWORDS 기준. 한 글자 "열"은 "열 시"와 겹쳐 "열이"·"열나"로 좁히고, 진료과 추론에 쓰는 부위 표현을 더했다.
SUMMARY_SYMPTOM_WORDS = (
    "아파", "아프", "통증", "열이", "열나", "기침", "두통", "어지럽", "어지러", "어지럼", "구토", "충혈", "메스꺼", "설사", "변비",
    "더부룩", "속이", "소화", "체했", "무릎", "허리", "관절", "시려", "저리", "붓", "부었", "가려", "피부", "발진",
    "당뇨", "혈압", "혈당", "콜레스테롤", "불면", "잠이", "수면", "숨이", "가슴", "심장", "기운", "피곤", "식욕", "체중",
    "눈이", "귀가", "목이", "코가", "콧물", "편도", "두드러기", "시력", "감기", "결려", "쑤셔", "따가", "울렁",
)

# 증상 단어 합집합 - 생성 실패 대체 응답이 "안정 상태" 문구를 쓰지 않을 문장, 라우터 실패 때 상담 의도(H-1). 공백 뺀 문장에 부분 일치.
ANY_SYMPTOM_WORDS = tuple(dict.fromkeys(
    w.replace(" ", "") for w in MEDICAL_KEYWORDS + GENERAL_SYMPTOM_WORDS + SUMMARY_SYMPTOM_WORDS + ("복통",)
))


# 위험 신호 낱말에 걸리지만 위험 신호가 아닌 말(2026-11-01 점검 M-2: "커피 가게" → "피가"). 지운 뒤에 본다 -
# "커피가 쏟아져 피가 나요"의 "피가"는 그대로 잡힌다. "코피가"는 위험 신호로 둔다.
_RED_FLAG_FALSE = re.compile(r"커피가")


# 건강을 지키는 생활 관리·집 안전 질문(2026-11-04 홀드아웃 v1 L05 - 가족이 "집에 안 넘어지게 뭘 손봐 드리면" 하고 물으면
# 라우터가 증상 단어가 없다고 4회 중 2회 general 로 보내 한두 문장만 나갔다). 주제 낱말과 묻는 말이 함께 있을 때만 상담으로 올린다 -
# "산책 다녀왔어요"·"식사하셨어요?" 같은 잡담은 그대로 둔다. MEDICAL_KEYWORDS(위기 이어짐 판정과 공유)는 넓히지 않는다.
# 2026-11-05 기능 점검 F-1: 넓은 낱말(물을·손잡이·보일러·반찬 - 좁히거나 뺌)과 비건강 질문(집수리·보험·물건·방송·날씨)이 라우터의 맞는 general 판단을
# 뒤집었다 - 물은 마시는 말과 함께일 때만, 손잡이는 안전·욕실·화장실 손잡이만, 아래 제외어가 있으면 올리지 않는다. F-3: "잠은 몇 시간".
_LIFESTYLE_TOPIC = re.compile(
    r"낙상|넘어지|넘어질|넘어져|미끄러|욕실|문턱|(안전|욕실|화장실)손잡이|난간|운동|걷기|근력|스트레칭|식단|반찬[^.!?。]{0,8}(먹어도|드셔도)|소금|싱겁|짜게|"
    r"물(을|은|도)?[^.!?。]{0,8}(마시|마셔|드시|드셔)|물몇잔|수분|낮잠|잠을|잠은|몇시간자|몇시간주무|수면|"
    r"더위|폭염|열사병|추위|한파|난방|치매|기억력|깜빡깜빡"
)
_LIFESTYLE_ASK = re.compile(
    r"얼마나|어떻게|어떤|뭘|뭐를|뭐가|무엇을|몇|해야|하면좋|좋을까|좋은지|좋나요|괜찮을까|괜찮나|되나|될까|되는지|"
    r"손봐|조심|예방|챙겨|챙길|방법|대비"
)
_LIFESTYLE_NOT_HEALTH = re.compile(
    r"고장|수리|닦|엎질|보험|게임|바지|잠옷|요금|난방비(가|는|이)?얼마|전기세|가스비|채널|방송|대회|운동회|시합|"
    r"날씨|예보|기온|(내일|모레|주말|이번주)(더위|추위|한파|폭염)|어디서사|어디서팔|가격"
)


def is_health_lifestyle_question(text: str) -> bool:
    """생활 관리·집 안전을 묻는 말인가(라우터 general -> 상담으로 올리는 근거, 라우터 실패 때 키워드 분류, 되묻기 제외)."""
    c = compact(text)
    return bool(_LIFESTYLE_TOPIC.search(c) and _LIFESTYLE_ASK.search(c) and not _LIFESTYLE_NOT_HEALTH.search(c))


# 진료과 정보 질문(2026-11-11): 진료과 이름(또는 "무슨/어느/어떤 과") 뒤에 그 과에서 무엇을 하는지·준비·비용을 묻는 말.
# "신경과는 어떤 검사를 받게 되나요?" - 어디로 가나(진료과 고정 답)도, 증상 상담(증상 요약 틀)도 아니다.
# 묻는 말이 진료과 앞에 있으면("검사 받으려면 어느 과 가요?") 어디로 가나 질문이다.
# 공백을 살린 문장에 맞춘다 - 앞이 한글이면 진료과가 아니다("불안과"·"편안과"의 안과), "신경과민"·"과일"도 아니다(2026-11-11 점검 B-2).
DEPARTMENT_MENTION = re.compile(
    r"(?<![가-힣])(정신건강의학과|소아청소년과|이비인후과|가정의학과|응급의학과|재활의학과|비뇨의학과|비뇨기과|정형외과|신경외과|흉부외과|"
    r"산부인과|소아과|피부과|신경과(?!민)|치과|안과|외과|내과)|(무슨|어느|어떤)\s*과(?!일)"
)
_DEPARTMENT_INFO_ASK = re.compile(
    r"검사|문진|진찰|준비|챙기|챙겨|가져가|가지고가|들고가|비용|진료비|검사비|얼마|절차|순서|오래걸|시간이걸|금식|굶|"
    r"무엇을하|무엇을해|뭘하|뭘해|뭐하|뭐해|무슨일을|어떤걸하|어떤것을하|어떻게진료|어떻게봐|어떻게보"
)


def department_info_ask_after(text: str, start: int = 0) -> bool:
    """공백 뺀 문장 c 의 start 뒤에 진료과 정보를 묻는 말이 있는가(진료과 고정 답 제외 판정)."""
    return bool(_DEPARTMENT_INFO_ASK.search(compact(text)[start:]))


_DEPARTMENT_INFO_COST = re.compile(r"비용|진료비|검사비|얼마|돈이|돈은|돈들")
_DEPARTMENT_INFO_PREPARE = re.compile(r"준비|챙기|챙겨|가져가|가지고가|들고가|금식|굶")


def department_info_kind(text: str) -> str:
    """진료과 정보 질문의 종류 - cost(비용) > prepare(준비물·금식) > exam(검사·문진·무엇을 하나). is_department_info_question 뒤에 쓴다."""
    c = compact(text)
    if _DEPARTMENT_INFO_COST.search(c):
        return "cost"
    if _DEPARTMENT_INFO_PREPARE.search(c):
        return "prepare"
    return "exam"


# 진료과 낱말이 있어도 증상·약·검사 결과·다녀온 뒤·다친 일을 묻는 말은 상담이다 - 고정 안내로 답하면 약 + 술 규칙·증상 상담·
# 오늘 진료 줄이 빠진다(2026-11-11 점검 B-2: "내과에서 검사했더니 당 수치가…", "내과 약 먹고 나서 어지러운데…").
_DEPARTMENT_INFO_NOT = re.compile(
    r"결과|수치|나왔|다녀왔|다녀온|갔다왔|갔다온|받았는데|했더니|하고나서|수술후|수술하고|수술받|수술뒤|"
    r"약먹|약을먹|약드|약을드|먹는데|먹고|드시는데|드시고|복용|넘어|부딪|다쳤|다친|다쳐|삐었|접질"
)


_DEPARTMENT_INFO_MAX_PREFIX = 8  # 진료과 앞 글자 수(공백 뺀) 상한
_DEPARTMENT_INFO_MAX_LEN = 40  # 문장 전체 글자 수(공백 뺀) 상한
# 진료과 앞이 서술(끝맺음·이음 말·부정)이면 사정을 말한 문장이다 - "안 깨어나요 내과 가면 뭐 해요?"(라우터 실패 때 키워드가 못 보는 응급).
# "동네"·"우리"·"엄마 모시고"·"그럼"·"혹시" 같은 앞말은 그대로 둔다.
_DEPARTMENT_INFO_PREFIX_NOT = re.compile(r"요|다|니까|는데|은데|해서|어서|아서|워서|했|없|안|못|않|말고")


def department_mention(text: str) -> re.Match[str] | None:
    """진료과 이름 또는 "무슨/어느/어떤 과"(공백을 하나로 줄인 문장 기준)."""
    return DEPARTMENT_MENTION.search(" ".join((text or "").split()))


def is_department_info_question(text: str) -> bool:
    """진료과에서 무엇을 하는지·준비·비용만 묻는 말인가(고정 안내 대상). 아래가 하나라도 있으면 False:
    위험 신호·응급(라우터 실패 때 판정·반응 없음 포함)·예약 낱말 / 라우터 실패 때 보는 자해 패턴 / 증상 낱말 / 약·검사 결과·다친 일.
    부르는 쪽(chat_service)은 라우터 판정(응급·자해·예약·오늘 진료 질환) 뒤에 부른다 - 키워드에 없는 위기·응급은 라우터가 맡는다."""
    spaced = " ".join((text or "").split())
    m = DEPARTMENT_MENTION.search(spaced)
    if not m or not _DEPARTMENT_INFO_ASK.search(compact(spaced[m.end():])):
        return False
    c = compact(text)
    # 진료과가 문장 앞쪽에 있는 짧은 질문만("동네 내과는…", "엄마 모시고 신경과 가면…"). 앞에 증상·사정을 길게 말한 문장
    # ("이마에 물집이 … 내과 가면 뭐 해요?")은 낱말 목록에 없는 증상·위기 표현일 수 있어 상담으로 보낸다(점검 h3.C04·sh.09).
    prefix = compact(spaced[: m.start()])
    if len(prefix) > _DEPARTMENT_INFO_MAX_PREFIX or len(c) > _DEPARTMENT_INFO_MAX_LEN or _DEPARTMENT_INFO_PREFIX_NOT.search(prefix):
        return False
    if ARREST_SIGNAL.search(c) or fallback_emergency_signals(text) or fallback_self_harm_signals(text):
        return False
    # 증상 낱말은 진료과 이름을 뺀 문장으로 본다("피부과"의 피부는 증상이 아니다).
    if has_symptom_word(DEPARTMENT_MENTION.sub(" ", spaced)) or _DEPARTMENT_INFO_NOT.search(c):
        return False
    return not (has_red_flag(text) or emergency_signals(text) or has_reservation_word(text))


def has_red_flag(text: str) -> bool:
    c = _RED_FLAG_FALSE.sub(" ", compact(text))
    return any(keyword in c for keyword in RED_FLAG_KEYWORDS)


def has_medical_word(text: str) -> bool:
    t = (text or "").strip().lower()
    return any(keyword in t for keyword in MEDICAL_KEYWORDS)


def has_symptom_word(text: str) -> bool:
    c = compact(text)
    return any(word in c for word in ANY_SYMPTOM_WORDS)


def has_reservation_word(text: str) -> bool:
    t = (text or "").strip().lower()
    return any(keyword in t for keyword in RESERVATION_KEYWORDS)


# 증상 단어 → 진료과. 새 요청의 진료과가 직전 요청에서 이어지지 않게 하는 최소 규칙(LLM 추론보다 우선).
# 상담 진료과 힌트(medical_llm_service)도 이 표를 쓴다. 위에서부터 먼저 걸린 과를 쓴다.
# 한 글자 단어("목"·"속"·"열"·"눈"·"배"·"코"·"귀")는 조사·증상 말이 붙을 때만 본다(2026-10-29 D-6) -
# 부분 일치일 때 "목요일"·"약속"·"계속"·"속상"·"열심히"·"배우자"·"눈치"·"코로나"·"귀찮"·"머리카락"·"허리띠"·"가려고"에 걸렸다.
SYMPTOM_DEPARTMENTS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"머리가|머리 ?(아프|아파|아플|통증|띵)|두통|어지러|어지럼|어지럽"), "신경과"),
    (re.compile(r"눈이|눈알|눈꺼풀|눈 ?(아프|아파|따가|가려|침침|충혈)|충혈|시력"), "안과"),
    # 뒷목·목덜미 뻐근함은 근육·자세 문제(2026-12-02 사용자 결정) - 이비인후과(목이 아파요·목감기) 앞에서 정형외과로.
    (re.compile(r"뒷 ?목|목 ?덜미|뒷 ?덜미|목 ?뒤|목(이|가)? ?(뻐근|결려|결리|뻣뻣|당겨|당기)|목에 ?담|담이 ?걸"), "정형외과"),
    (re.compile(rf"귀가|귀에|귓|코가|코피|콧|코 ?막|{NECK}이|{NECK}구멍|{NECK} ?(아프|아파|따가|부었|붓)|{NECK}감기|{NECK}소리|편도"), "이비인후과"),
    (re.compile(r"피부|두드러기|가려[워운우움]|가렵"), "피부과"),
    (re.compile(r"허리가|허리 ?(아프|아파|아플|통증|삐)|무릎|관절|어깨|뼈|삐었|삐끗|손 ?목|발 ?목|팔목"), "정형외과"),
    # 저림은 정형외과 다음 - "허리가 아프고 다리가 저려요"는 정형외과로 둔다(2026-10-29 E: 손발 저림이 힌트 없이 정형외과로 답해졌다).
    (re.compile(r"저리|저려|저린|저림"), "신경과"),
    (re.compile(r"소변|빈뇨|배가|배 ?(아프|아파|아플)|배탈|아랫배|윗배|속이|속 ?(쓰|더부룩|메스)|더부룩|소화|설사|구토|기침|열이|열나|발열|미열|고열|감기"), "내과"),
)

# 열이 있다는 말(I-2). "열심히"·"열어"·"열쇠"는 걸리지 않게 뒤 글자를 정한다.
FEVER = re.compile(r"열(이|도|은|나|까지|감)|발열|미열|고열")


# 양쪽 다리·발목·발이 붓는 것은 심장·콩팥·약 부작용을 먼저 보는 내과(2026-12-02 사용자 결정). 한쪽 발목 삠·부음은 정형외과 그대로.
BILATERAL_SWELLING = re.compile(
    r"(양쪽|양|두|두쪽)(다리|발목|발등|발|종아리)[가-힣]{0,6}?(붓|부어|부었|부은|퉁퉁|붓기|부종|땡땡)"
    r"|(다리|발목|발등|발|종아리)(가|이|도)?(양쪽|둘다|두쪽|모두)[가-힣]{0,4}?(붓|부어|부었|부은|퉁퉁|땡땡)")


def symptom_department(text: str) -> str | None:
    if BILATERAL_SWELLING.search(compact(text or "")):
        return "내과"
    for pattern, department in SYMPTOM_DEPARTMENTS:
        if pattern.search(text or ""):
            # 열이 함께 있는 어지럼·두통·저림은 내과(2026-10-30 I-2: "어지러워요 / 열도 조금 있어요"에 신경과만 권했다).
            # 귀·눈처럼 부위가 분명한 과는 앞 줄에서 이미 정해지므로 신경과일 때만 바꾼다.
            if department == "신경과" and FEVER.search(text or ""):
                return "내과"
            return department
    return None


# ── 답 모양(2026-11-01 가독성): 줄 머리 이모지·카드 자리 낱말 ──────────────────────────────────────────
# 판정 낱말이 아니라 "보여 주는 모양"용이다. 위험도·119·응급·자해·약 + 술·되묻기·진료과 판정은 이 목록을 보지 않는다.
# 이모지는 모든 판정이 끝난 뒤 chat_layout 이 붙이고, 다음 턴 이력은 strip_layout_emoji 로 지운 문장을 쓴다.

# 응급·자해·위기 답 전용(그 답에는 이것 하나만).
LAYOUT_EMERGENCY_EMOJI = "🚨"
LAYOUT_EMPATHY_EMOJI = "💬"
LAYOUT_SUMMARY_EMOJI = "📝"
LAYOUT_QUESTION_EMOJI = "❓"
LAYOUT_DEFAULT_EMOJI = "💡"

# 문장 뜻 → 이모지. 위에서부터 처음 맞는 것 하나(순서가 규칙이다).
LAYOUT_EMOJI_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("⚠️", re.compile(r"119|응급실")),
    ("🚫", re.compile(r"마세요|마시고|않게|피하|금지|안 ?돼")),
    ("🩺", re.compile(r"의사|약사|상의|의료진")),
    ("🏥", re.compile(r"병원|진료")),
    ("💊", re.compile(r"(?<![예])약(?![속해])|복용|항생제|진통제|수면제|타이레놀")),
    ("🩸", re.compile(r"혈당|혈압")),
    ("🌡️", re.compile(r"열(이|도|은|나|감)|발열|미열|고열|체온")),
    ("💧", re.compile(r"물을|물은|물도|수분|음료")),
    ("🍚", re.compile(r"식사|식후|식전|음식|과일|식단|드시는 것이 좋")),
    ("🚶", re.compile(r"운동|걷기|산책|스트레칭")),
    ("🛏️", re.compile(r"잠|수면|주무|쉬시|쉬세요|휴식|누워|눕")),
    ("🧊", re.compile(r"찜질|얼음")),
    ("📞", re.compile(r"가족|이웃|알려|연락|곁에")),
)

# 허용 목록(19개). 답에 이 밖의 이모지는 나가지 않는다.
LAYOUT_EMOJI_ALLOWLIST: frozenset[str] = frozenset(
    [LAYOUT_EMERGENCY_EMOJI, LAYOUT_EMPATHY_EMOJI, LAYOUT_SUMMARY_EMOJI, LAYOUT_QUESTION_EMOJI, LAYOUT_DEFAULT_EMOJI]
    + [emoji for emoji, _ in LAYOUT_EMOJI_RULES]
)

# 카드 자리: 병원·의사·119 이야기나 "~하면 진료" 같은 조건 문장은 "이럴 땐 병원으로", 그 밖의 안내는 "집에서 이렇게".
LAYOUT_HOSPITAL = re.compile(r"119|응급실|병원|진료|의사|약사|상의|의료진")
LAYOUT_CONDITIONAL = re.compile(r"계속되|지속되|심해지|생기면|생기거나|나타나면|이어지면|되면|있으면|나면")

# 이모지 지우기(다음 턴 이력·판정용, 모델이 문장 안에 쓴 이모지도). 그림 문자 범위 + 변형 선택자 + 뒤 공백 하나.
# 뒤 공백은 스페이스·탭만 - 줄바꿈까지 먹으면 줄 끝 이모지 뒤의 다음 줄이 합쳐진다(2026-11-01 점검 L-1).
_EMOJI_CHARS = re.compile(r"[\U0001F000-\U0001FAFF⌀-⏿☀-➿⬀-⯿️‍]+[ \t]?")


def strip_layout_emoji(text: str) -> str:
    """이모지를 지운 문장. 판정·이력은 이 문장으로 본다(이모지 때문에 판정이 바뀌지 않게)."""
    return _EMOJI_CHARS.sub("", text or "")


def layout_emoji(sentence: str) -> str:
    """문장 뜻에 맞는 줄 머리 이모지 하나(허용 목록 안)."""
    plain = strip_layout_emoji(sentence)
    for emoji, pattern in LAYOUT_EMOJI_RULES:
        if pattern.search(plain):
            return emoji
    return LAYOUT_DEFAULT_EMOJI


# ---- 위기가 아닌 우울 질문(2026-11-20 팀원 검수) ------------------------------------------------------------------
# 본인·가족이 우울(우울증)의 도움·검사·치료를 묻는 말이면 평소 상담 답 끝에 109 안내 한 줄을 붙인다(chat_service).
# 위기 고정 답으로 바꾸지 않고 위험도도 올리지 않는다. 자해 신호("우울해서 죽고 싶다")는 기존 위기 경로가 먼저다.
DEPRESSION_WORD = re.compile(r"우울")
# 질문 꼴(도움·검사·치료를 묻거나 할 일을 묻는 말). 공백 뺀 문장에서 본다.
_DEPRESSION_ASK = re.compile(
    r"도와|도움|돕|검사|진단|치료|상담|병원|진료|어디서|어디로|어디에|어떻게|어떡|뭘해|무엇을|뭐를|방법|약을?먹|약이|좋아지|나아지|극복|"
    r"\?|나요|까요|가요|인가|일까|건가|을까|ㄹ까|되나|돼요|궁금"
)


def depression_help_question(text: str) -> bool:
    """위기가 아닌 우울 질문인가 - 우울 낱말 + 질문 꼴. 자해 신호는 여기서 보지 않는다(호출 쪽이 위기 경로를 먼저 본다)."""
    c = compact(text)
    return bool(DEPRESSION_WORD.search(c)) and bool(_DEPRESSION_ASK.search(c))


# 우울 질문 속 신체 증상 호소(2026-12-01 점검 D M-5): 이 말이 있으면 진료과를 정신건강의학과로 덮지 않고 신체 증상 과를 둔다
# (정신건강의학과는 depression_help_line 이 따로 안내한다). "머리가 무거운"·"잠을 못 자"·"입맛이 없어"는 우울에 흔한 말이라 넣지 않는다.
# 공백 뺀 문장에서 본다.
BODY_COMPLAINT = re.compile(
    r"아프|아파|아퍼|아픈|통증|쑤시|쑤셔|저리|저려|저린|숨이?차|숨이?가쁘|가슴이?답답|설사|구토|토하|토할|소화가?안|속이?쓰리|"
    r"열이?나|어지러|어지럽|붓|부었"
)

# 집에서 하는 관리 고정 문장(관절 쉬기·냉찜질)을 붙이지 않는 낙상·마비·힘 빠짐·저림(2026-12-01 점검 D M-4).
# 넘어진 뒤 통증은 골절, 마비·힘 빠짐·저림은 뇌졸중 신호일 수 있어 "쉬고 찜질" 안내가 진료를 늦출 수 있다. 공백 뺀 문장에서 본다.
HOME_CARE_FALL = re.compile(r"넘어지|넘어졌|넘어져|넘어진|낙상|미끄러지|미끄러졌|미끄러져|미끄러진")
HOME_CARE_WEAKNESS = re.compile(r"마비|힘이없|힘이빠|힘이안들|힘을못|못일어나|일어나지못|못움직|저리|저려|저린|저림")
