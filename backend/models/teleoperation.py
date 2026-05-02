"""Teleoperation-related models."""

from typing import Literal

from pydantic import BaseModel, Field


class TeleoperationRequest(BaseModel):
    """Teleoperation start request."""

    display_data: bool = Field(True, description="Whether to show Rerun visualization")
    arm: Literal["both", "left", "right"] = Field(
        "both",
        description="For bimanual mode, choose both arms or a single side to teleoperate.",
    )


class TeleoperationResponse(BaseModel):
    """Teleoperation start response."""

    process_id: str = Field(..., description="Process identifier for tracking")
    message: str = Field(..., description="Status message")
