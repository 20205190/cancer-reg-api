from unittest.mock import patch
import pytest
from pydantic import ValidationError

# 실제 MLflow 서버 연결 없이 테스트
with patch("mlflow.pyfunc.load_model") as mock_model, \
     patch("mlflow.MlflowClient") as mock_client:

    mock_client.return_value.get_model_version_by_alias.return_value.version = "2"

    from app.main import health, predict, Item, model


# 테스트 1. 서버 상태 확인
def test_health():
    result = health()
    assert result["status"] == "ok"
    assert result["version"] == "2"


# 테스트 2. 정상 입력 확인
def test_valid_input():
    item = Item(features=[1.0] * 30)
    assert len(item.features) == 30


# 테스트 3. 잘못된 입력 차단 확인
def test_invalid_input():
    with pytest.raises(ValidationError):
        Item(features=[1.0] * 29)


# 테스트 4. 예측 결과 변환 확인
def test_predict():
    model.predict.return_value = [0, 1]

    items = [
        Item(features=[1.0] * 30),
        Item(features=[2.0] * 30)
    ]

    result = predict(items)

    assert result["pred"] == ["malignant", "benign"]
    assert result["notice"] == "교육용, 진단 사용 불가"
