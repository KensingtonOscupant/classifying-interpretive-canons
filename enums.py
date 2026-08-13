# models/enums.py
from enum import StrEnum

class CategoryType(StrEnum):
    ARGUMENTS = "arguments"
    DEUTUNGEN = "deutungen"


class Category(StrEnum):
    def __new__(cls, value: str, category_type: CategoryType):
        obj = str.__new__(cls, value)
        obj._value_ = value
        obj.category_type = category_type
        return obj
    
    NICHT_ABSTRAKT = ("nicht_abstrakt", CategoryType.DEUTUNGEN)
    KONKRETES_GESETZ = ("konkretes_gesetz", CategoryType.DEUTUNGEN)
    NICHT_SELBST_AUFGESTELLT = ("nicht_selbst_aufgestellt", CategoryType.DEUTUNGEN)
    ARGUMENT = ("argument", CategoryType.ARGUMENTS)
    WORTLAUT = ("wortlaut", CategoryType.ARGUMENTS)
    SYSTEMATIK = ("systematik", CategoryType.ARGUMENTS)
    GESCHICHTE = ("geschichte", CategoryType.ARGUMENTS)
    ZWECK = ("zweck", CategoryType.ARGUMENTS)

    @classmethod
    def by_type(cls, category_type: CategoryType) -> list["Category"]:
        return [member for member in cls if member.category_type is category_type]

class Split(StrEnum):
    TRAIN = "train"
    VALIDATION = "validation"
    TEST = "test"

class ArgumentCategory(StrEnum):
    WORTLAUT = "wortlaut"
    SYSTEMATIK = "systematik"
    GESCHICHTE = "geschichte"
    ZWECK = "zweck"
    ARGUMENT = "argument"