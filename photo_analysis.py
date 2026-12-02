"""One upload and one local analysis request, with independent module failures."""
import logging
from models import ModelError
from activity_posts import recognize_activity
from photo_posts import recognize_photo
from people_analysis import analyze_people
from scratch.photo_tags import decode_photo


def analyze_photo(content):
    decode_photo(content)  # Reject invalid uploads before running any model.
    result = {'activity': None, 'objects': None, 'people': None, 'errors': []}
    for key, name, handler in (
        ('activity', 'Activity', recognize_activity),
        ('objects', 'Objects', recognize_photo),
        ('people', 'People', analyze_people),
    ):
        try:
            # Each model owns its inference lock; no enclosing lock or GPU work.
            result[key] = handler(content)
        except ModelError as error:
            result['errors'].append({'module': key, 'name': name, 'message': str(error)})
        except Exception:
            logging.exception('Photo analysis module failed: %s', key)
            result['errors'].append({'module': key, 'name': name, 'message': f'{name} analysis is unavailable; you can add clues manually.'})
    result['partial'] = bool(result['errors'])
    result['notice'] = 'Clues are analyzed on this machine only. Remove wrong items, add missing ones, then confirm everything before writing posts.'
    return result
