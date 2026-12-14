from vendor.mavrl.types import FeedbackType
from vendor.mavrl.feedback.pref import PreferenceModule
from vendor.mavrl.feedback.demo import DemonstrationsDecoder
from vendor.mavrl.feedback.rate import RatingModule
from vendor.mavrl.feedback.stop import StopModule
#added next line
from vendor.mavrl.feedback.rank import RankingModule

def make_nll(fb_type: FeedbackType, **kwargs):
    if fb_type == FeedbackType.PREF:
        return PreferenceModule()
    elif fb_type == FeedbackType.DEMO:
        return DemonstrationsDecoder()
    elif fb_type == FeedbackType.RATE:
        return RatingModule()
    elif fb_type == FeedbackType.STOP:
        return StopModule()
    #added next 2 lines
    elif fb_type == FeedbackType.RANK:
        return RankingModule()
    else:
        raise ValueError(f"Invalid feedback type: {fb_type.value}")