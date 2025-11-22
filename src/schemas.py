from typing import Optional

from fastapi import UploadFile, File
from pydantic import BaseModel

class ConcentrateRequest(BaseModel):
    frame : UploadFile = File(...)

class ConcentrateResponse(BaseModel):
    status : bool
    action : Optional[str]


class ConcentrateFeatures(BaseModel):
    use_phone : bool
    blink_rate : float
    face_occluded : float
    yawn : bool