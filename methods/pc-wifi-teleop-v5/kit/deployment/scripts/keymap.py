def classify(keys):
    k=frozenset(keys)
    if 'esc' in k: return 'quit'
    if k=={'space'}: return 'arm'
    if 'space' in k: return 'brake'
    if k=={'tab'}: return 'dance'
    if k in (frozenset(),frozenset({'shift'})): return 'idle'
    for chord,name in [('w','forward'),('s','back'),('a','left'),('d','right'),
                       ('wa','arcL'),('wd','arcR'),('q','sideL'),('e','sideR')]:
        if k==frozenset(chord): return name
    if k=={'shift','w'}: return 'up'
    if k=={'shift','s'}: return 'down'
    return 'conflict'


MOTION={'forward','back','left','right','arcL','arcR','sideL','sideR','up','down'}
VALID=MOTION|{'idle','arm','brake','dance','quit','conflict'}

