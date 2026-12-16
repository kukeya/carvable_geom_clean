__device__ NearestResult nearest_capped_result(
 double3 p,double cap2,const double* tris,const int* original,
 const double* lows,const double* highs,const int* left,const int* right,const int* start,const int* count){
 double best=cap2;int face=-1,origbest=2147483647;double3 closest=make_double3(0,0,0);int stack[64],top=0;stack[top++]=0;bool bad=false;
 while(top){int n=stack[--top];if(box_dist2(p,lows+3*n,highs+3*n)>best)continue;
  if(count[n]>0){for(int t=start[n];t<start[n]+count[n];t++){const double* x=tris+9*t;double3 q=triangle_cp(p,load3(x),load3(x+3),load3(x+6));double dd=dist2(p,q);int oid=original[t];if(dd<best||(dd==best&&oid<origbest)){best=dd;face=t;origbest=oid;closest=q;}}}
  else {int a=left[n],b=right[n];double da=box_dist2(p,lows+3*a,highs+3*a),db=box_dist2(p,lows+3*b,highs+3*b);if(top>60){bad=true;break;}if(da<db){if(db<=best)stack[top++]=b;if(da<=best)stack[top++]=a;}else{if(da<=best)stack[top++]=a;if(db<=best)stack[top++]=b;}}
 }
 return {best,face,origbest,closest,bad};
}

