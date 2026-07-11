from dotenv import load_dotenv
from typing import Optional, Literal
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, Field

load_dotenv()

model = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0
)

class Review(BaseModel):
    key_themes: list[str] = Field(
        description="Write down all the key themes discussed in the review in a list"
    )

    summary: str = Field(
        description="Give a brief summary of the review"
    )

    sentiment: Literal["pos", "neg"] = Field(
        description="Return either positive or negative sentiment of the review"
    )

    pros: Optional[list[str]] = Field(
        default=None,
        description="Write down all the pros inside a list"
    )

    cons: Optional[list[str]] = Field(
        default=None,
        description="Write down all the cons inside a list"
    )

    name: Optional[str] = Field(
        default=None,
        description="Write the name of the reviewer"
    )

structured_model = model.with_structured_output(Review)

result = structured_model.invoke("""
I've been using this smartphone for about three weeks. The display is bright, colorful, and looks amazing even in direct sunlight. The performance is smooth, and apps open quickly without any lag. The battery easily lasts a full day, and the fast charging feature is very convenient.

However, the phone comes with a lot of pre-installed apps that cannot be uninstalled, which is frustrating. The camera performs well during the day but struggles in low-light conditions, producing noisy images. After long gaming sessions, the device also becomes noticeably warm. Additionally, the software interface feels outdated compared to other smartphones in the same price range.

Overall, it's a solid smartphone with excellent performance, battery life, and display quality, but the software experience and camera still need improvement.

Review by Shivam.
""")

print(result)