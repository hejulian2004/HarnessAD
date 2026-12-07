import re

NON_ENGLISH_SCRIPT=re.compile(r'[\u3400-\u9fff\uf900-\ufaff\u3040-\u30ff\uac00-\ud7af\u0400-\u052f\u0600-\u06ff]')

def english(value,field='instruction'):
    if not isinstance(value,str):raise ValueError(field+' must be English text')
    if NON_ENGLISH_SCRIPT.search(value):
        raise ValueError(field+' must be written in English; preserve source-language evidence separately')
    return value

def messages_english(messages):
    for message in messages:
        if message.get('role') not in ('system','developer'):continue
        content=message.get('content')
        if isinstance(content,str):english(content,'System/developer prompt')
        elif isinstance(content,list):
            for part in content:
                if part.get('type')=='text':english(part.get('text'),'System/developer prompt')

def descriptions_english(value):
    if isinstance(value,dict):
        for key,item in value.items():
            if key in ('description','title') and isinstance(item,str):english(item,'Tool '+key)
            else:descriptions_english(item)
    elif isinstance(value,list):
        for item in value:descriptions_english(item)
