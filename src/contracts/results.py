from enum import Enum
from typing import Annotated, Literal

from pydantic import BaseModel, Field

from .enums import FacialExpression, HapticPattern, MobileAction, VoiceIntent
from .features import InferenceFeature
from .models import MAX_CONFIDENCE, MIN_CONFIDENCE, MIN_DISTANCE, StrictModel

Confidence = Annotated[float, Field(ge=MIN_CONFIDENCE, le=MAX_CONFIDENCE)]
Distance = Annotated[float, Field(ge=MIN_DISTANCE)]

MIN_CURRENCY_DENOMINATION = 5
MAX_CURRENCY_DENOMINATION = 200
DEFAULT_CURRENCY = "EGP"


class FeatureResult(BaseModel):
    confidence: Confidence


OcrBlockType = Literal["heading", "paragraph"]


class OcrBlock(StrictModel):
    """one piece of text in reading order"""

    blockType: OcrBlockType
    text: str


class OcrResult(FeatureResult):
    detectedLanguage: str
    extractedText: str
    arabicSimplifiedText: str
    blocks: list[OcrBlock] = Field(default_factory=list)


class VoiceCommandResult(FeatureResult):
    userInput: str
    detectedIntent: VoiceIntent
    spokenResponse: str
    actionToTriggerOnMobile: MobileAction


class SceneStatus(str, Enum):
    OK = "ok"
    BAD_PHOTO = "bad_photo"
    NOT_SURE = "not_sure"


class SceneDescriptionResult(FeatureResult):
    """status is the real signal and older senders may leave it out"""

    description: str
    detectedObjects: list[str]
    status: SceneStatus = SceneStatus.OK


class CurrencyResult(FeatureResult):
    denomination: int = Field(
        ge=MIN_CURRENCY_DENOMINATION,
        le=MAX_CURRENCY_DENOMINATION,
    )
    currency: str = DEFAULT_CURRENCY
    spokenAnnouncement: str
    condition: str


class ColorResult(FeatureResult):
    colorNameArabic: str
    colorNameEnglish: str
    hexCode: str
    disclaimer: str


class TrafficSignResult(FeatureResult):
    signName: str
    spokenMeaning: str


class FaceExpressionResult(FeatureResult):
    expression: FacialExpression
    spokenDescription: str


class ObstacleResult(FeatureResult):
    hazardDetected: bool
    obstacleType: str | None = None
    distanceMeters: Distance | None = None
    hapticAlertPattern: HapticPattern
    spokenWarning: str


RESULT_MODELS: dict[InferenceFeature, type[FeatureResult]] = {
    InferenceFeature.OCR: OcrResult,
    InferenceFeature.VOICE_COMMAND: VoiceCommandResult,
    InferenceFeature.SCENE_DESCRIPTION: SceneDescriptionResult,
    InferenceFeature.CURRENCY_RECOGNITION: CurrencyResult,
    InferenceFeature.COLOR_DETECTION: ColorResult,
    InferenceFeature.TRAFFIC_SIGN_RECOGNITION: TrafficSignResult,
    InferenceFeature.FACE_EXPRESSION: FaceExpressionResult,
    InferenceFeature.OBSTACLE_DETECTION: ObstacleResult,
}