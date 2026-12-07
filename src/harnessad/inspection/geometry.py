import math

import numpy as np

def root_box(box, matrix):
    x1,y1,x2,y2=box
    points=np.asarray(matrix)@np.array([[x1,x2-1,x1,x2-1],[y1,y1,y2-1,y2-1],[1,1,1,1]])
    return [int(math.floor(points[0].min())),int(math.floor(points[1].min())),
        int(math.ceil(points[0].max()+1)),int(math.ceil(points[1].max()+1))]
