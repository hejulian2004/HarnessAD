import base64
import io
import math

from harnessad.core.common import encoded

def estimate_tokens(messages,tools=(),model=None,*,counter=None):
    from harnessad.transport.token_estimator import estimator
    counter=counter or estimator(model)
    count=16+12*len(messages)+counter.text(encoded(tools))
    for message in messages:
        if message.get('role') == 'assistant' and 'responses_output' in message:
            count += counter.text(encoded(message['responses_output']))
            continue
        for key,value in message.items():
            if key=='content' and isinstance(value,list):
                for part in value:
                    if not isinstance(part,dict):count+=counter.text(encoded(part))
                    elif part.get('type')=='text':count+=counter.text(part.get('text',''))
                    elif part.get('type')!='image_url':count+=counter.text(encoded(part))
            elif value is not None:
                count+=counter.text(value if isinstance(value,str) else encoded(value))
    for part in [part for message in messages if isinstance(message.get('content'),list)
            for part in message['content'] if isinstance(part,dict) and part.get('type')=='image_url']:
        image=part['image_url'];url=image.get('url') if isinstance(image,dict) else image
        charge=4096
        if isinstance(url,str) and url.startswith('data:image/'):
            try:
                from PIL import Image
                with Image.open(io.BytesIO(base64.b64decode(url.split(',',1)[1]))) as picture:
                    w,h=picture.size;charge=1024+1024*max(1,math.ceil(w/512))*max(1,math.ceil(h/512))
            except Exception:pass
        count+=charge
    return count
