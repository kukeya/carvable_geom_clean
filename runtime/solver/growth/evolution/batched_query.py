import numpy as np


def batched_scene(base, limit=1024):
    class BoundedScene(base):
        def query(self, centers, indices):
            if len(centers)<=limit:
                return super().query(centers,indices)
            answer={}
            for start in range(0,len(centers),limit):
                end=min(len(centers),start+limit)
                partial=super().query(centers[start:end],indices[start:end])
                if not answer:
                    answer={key:np.empty((len(centers),)+value.shape[1:],dtype=value.dtype) for key,value in partial.items()}
                for key,value in partial.items():
                    answer[key][start:end]=value
            return answer
    return BoundedScene
