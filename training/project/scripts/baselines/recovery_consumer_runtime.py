"""Explicit isolated function namespaces for immutable consumer reuse.

No imported module's globals are modified. The caller pins both the original
source and its wrapper; replacements are explicit dependency injection only.
"""
from types import FunctionType
import hashlib


def isolated(function, replacements):
    namespace=dict(function.__globals__)
    namespace.update(replacements)
    result=FunctionType(function.__code__,namespace,function.__name__,function.__defaults__,function.__closure__)
    result.__kwdefaults__=dict(function.__kwdefaults__ or {})
    result.__annotations__=dict(function.__annotations__)
    return result


def presentation_literal(function,before,after):
    """An explicitly audited single prose correction; no bytecode changes."""
    consts=function.__code__.co_consts
    if sum(type(value) is str and value==before for value in consts)!=1 or before==after:
        raise ValueError('Presentation correction must match exactly one known string literal')
    changed=[i for i,value in enumerate(consts) if type(value) is str and value==before]
    replacement=tuple(after if i in changed else value for i,value in enumerate(consts))
    code=function.__code__.replace(co_consts=replacement)
    if code.co_code!=function.__code__.co_code or [i for i,(a,b) in enumerate(zip(consts,code.co_consts)) if a!=b]!=changed:
        raise ValueError('Presentation repair changed computation')
    result=FunctionType(code,dict(function.__globals__),function.__name__,function.__defaults__,function.__closure__)
    result.__kwdefaults__=dict(function.__kwdefaults__ or {})
    result.__annotations__=dict(function.__annotations__)
    return result,dict(kind='presentation_only_literal_replacement',original_literal=before,replacement_literal=after,
        original_occurrences=1,changed_co_consts_indices=changed,co_code_unchanged=True,
        co_code_sha256=hashlib.sha256(code.co_code).hexdigest(),all_other_constants_unchanged=True)
