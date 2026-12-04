"Expose the same text contract as Tencent."

from wrapper.tencent_s2tt.api import build_app as shared_app
from .backend import Backend


def build_app(served=None):
    return shared_app(served, factory=Backend, family="youdao")
