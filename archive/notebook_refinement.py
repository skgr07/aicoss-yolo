# Unchanged function bodies extracted from historical notebook cell 11.
# Model loading, absolute server paths, and execution outputs excluded.
# Team project code: individual ownership is not inferred.
import numpy as np

def bbox_to_corners_center(box):
    x1, y1, x2, y2 = box
    corners = np.array([
        [x1, y1],
        [x2, y1],
        [x2, y2],
        [x1, y2]
    ], dtype=np.float32)

    center = np.array([(x1+x2)/2, (y1+y2)/2], dtype=np.float32)
    return corners, center

def corners_to_12pts(corners):
    pts = []
    for i in range(4):
        p1 = corners[i]
        p2 = corners[(i+1)%4]
        for t in [0.25, 0.5, 0.75]:
            pts.append(p1*(1-t) + p2*t)
    return np.array(pts, dtype=np.float32)

def sort_points_around_center(boundary: np.ndarray, center: np.ndarray) -> np.ndarray:
    """
    boundary : (N,2)
    center   : (2,)
    각 boundary 점을 center 기준 각도(arctan2)로 정렬 (반시계 방향).
    """
    v = boundary - center[None, :]          # (N,2)
    angles = np.arctan2(v[:, 1], v[:, 0])   # [-pi, pi]
    order = np.argsort(angles)
    return boundary[order]

def refine_points_far_edge_with_band(
    edge_map: np.ndarray,
    pts_points: np.ndarray,
    band_width: int = 1,
    step_r: float = 1.0,
) -> np.ndarray:
    
    H, W = edge_map.shape[:2]
    pts_points = pts_points.astype(np.float32)

    center = pts_points[-1].copy()        # (2,)
    boundaries = pts_points[:-1].copy()   # (12,2)

    refined_boundaries = []

    for p in boundaries:
        d = p - center #center와 각 boundary 점 사이 거리 
        R = np.linalg.norm(d) #||d||
        if R < 1e-3: #boundary가 거의 center랑 같은 경우는 제외(bbox 회귀 과정에서부터 문제생긴경우)
            refined_boundaries.append(p)
            continue

        u = d / R #단위벡터로 변환
        n = np.array([-u[1], u[0]], dtype=np.float32) #법선벡터 구함

        extra_margin = 5.0 
        r_max = R + extra_margin #탐지된 boundary 외에 추가 edge 가능성
        r = 0.0
        
        best_q = None

        while r <= r_max:
            base = center + r * u
            x_base, y_base = int(round(base[0])), int(round(base[1]))

            if x_base < 0 or x_base >= W or y_base < 0 or y_base >= H:
                break

            for dn in range(-band_width, band_width + 1):
                q = base + dn * n #한줄 아니고 band 단위로 검사
                x, y = int(round(q[0])), int(round(q[1]))
                if x < 0 or x >= W or y < 0 or y >= H:
                    continue

                val = edge_map[y, x]
                if val > 0: #Canny 결과에서 edge 존재하면 best q를 현재 q로
                    best_q = q

            r += step_r

        if best_q is None:
            refined_boundaries.append(p) 
        else:
            refined_boundaries.append(best_q)

    refined_boundaries = np.stack(refined_boundaries, axis=0)  # (12,2)
    return np.concatenate([refined_boundaries, center[None, :]], axis=0)
