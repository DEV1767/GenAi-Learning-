from pydantic import BaseModel,EmailStr,Field
from typing import Optional


class Student(BaseModel):
    name:str
    age:Optional[int]=None
    email:EmailStr
    cgpa:float=Field(gt=0,lt=10)
    
    
new_Student={'name':'shivam','email':'shivam@example.com','cgpa':8.5}

student=Student(**new_Student)

print(student)