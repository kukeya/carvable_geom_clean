"""CPU checks for the zero level topology adapter."""
import unittest
import torch
from .meshing import ClosingGrid, deterministic_marching_cubes, edge_vertices


class MeshTests(unittest.TestCase):
    def test_endpoint_and_priority(self):
        c = torch.tensor([[0,1,2],[1,1,2]], dtype=torch.int32)
        k = torch.tensor([[0,1,0]])
        for v,x in [([-1.,3.],.25),([-1.,2.e-6],1.),([-1.e-6,2.],0.),
                    ([-2.e-7,2.e-7],1.),([0.,0.],1.),([-1.e-5,1.e-5],.5)]:
            a = edge_vertices(c,torch.tensor(v),k)
            self.assertEqual(a.dtype,torch.float64)
            self.assertEqual(a.tolist(),[[x,1.,2.]])
        self.assertEqual(edge_vertices(c,torch.tensor([-1.,3.]),k[:0]).shape,(0,3))

    def test_two_calls_use_current_field_and_keep_faces(self):
        coords=torch.tensor([[0,0,0],[1,0,0],[0,1,0],[0,0,1]],dtype=torch.int32)
        keys=torch.tensor([[0,1,0],[0,2,0],[0,3,0]])
        faces=torch.tensor([[0,1,2]])
        class MockGrid:
            def marching_cubes(self,field):
                # A poisoned coordinate would propagate if either call used the original positions.
                return torch.full((3,3),float('nan')),faces,keys
        surface=ClosingGrid(MockGrid(),coords,deterministic_marching_cubes)
        for field,t in [([-1.,3.,3.,3.],.25),([-1.,1.,1.,1.],.5)]:
            v,f,k=surface.marching_cubes(torch.tensor(field).reshape(-1,1))
            self.assertIs(f,faces)
            self.assertIs(k,keys)
            self.assertTrue(torch.equal(v,torch.eye(3,dtype=torch.float64)*t))
        with self.assertRaises(ValueError):
            edge_vertices(coords,torch.zeros(4,2),keys)
