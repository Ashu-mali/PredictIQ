from typing import Literal
from pydantic import BaseModel, Field, ConfigDict
class Sensors(BaseModel):
    model_config=ConfigDict(extra="forbid",allow_inf_nan=False)
    type:Literal["L","M","H"]
    air_temperature:float=Field(ge=200,le=450,description="Air temperature, Kelvin")
    process_temperature:float=Field(ge=200,le=500,description="Process temperature, Kelvin")
    rotational_speed:float=Field(gt=0,le=10000,description="Rotational speed, rpm")
    torque:float=Field(ge=0,le=500,description="Torque, N·m")
    tool_wear:float=Field(ge=0,le=2000,description="Tool wear, minutes")
class Batch(BaseModel):
    model_config=ConfigDict(extra="forbid")
    records:list[Sensors]=Field(min_length=1,max_length=200)
class CsvBatch(BaseModel):
    model_config=ConfigDict(extra="forbid")
    csv:str=Field(min_length=1,max_length=100000)
