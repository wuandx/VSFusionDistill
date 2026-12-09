"""Join the locked visual judgments to the frozen source and label records."""
from collections import Counter
import json
import os

from review import HERE, PROTOCOL, RELEASE, digest, get_rows, read

CLIPPED = {
    23: '连续强回波沿框的上沿向右延伸，右端主体超过右边界',
    85: '高亮宽主体从下边界继续延伸，左侧边界也紧贴主体',
}
UNCERTAIN = {
    **dict.fromkeys((1, 2, 46, 47, 48, 49), '框外分叉长线与疑似支架相连，目标端部和支架边界难分'),
    **dict.fromkeys((3, 4, 5, 6, 7, 8, 24, 26, 27, 29), '强斜回波上端接近框边，邻近弱散射点是否属于主体难判'),
    **dict.fromkeys((41, 42, 43), '弱的连续回波靠近上沿，末端与颗粒状散射相接'),
    **dict.fromkeys((44, 45), '框外上方有与主回波相接的高亮团，目标端部和装置回波难分'),
    58: '微弱长线从框底向下延伸，与上段强回波相接，目标和装置归属难定',
    **dict.fromkeys((64, 65, 66), '框下方有弱窄尾和散点，是否属于目标端部难判'),
    **dict.fromkeys((68, 69), '弧形回波左端贴边并向下垂，短尾与背景难分'),
    **dict.fromkeys((81, 83), '框底紧贴低亮回波，底部细亮点是否连续难判'),
}


def save_category_only(rows, path):
    original = RELEASE / 'train-core-and-pseudo.coco.json'
    data = read(original)
    by_sample = {row['sample']: row for row in rows}
    corrections = {im['id']: by_sample[im['sample']] for im in data['images'] if im['sample'] in by_sample}
    assert len(corrections) == 85 and len(data['images']) == len(data['annotations']) == 2077
    changed = set()
    for annotation in data['annotations']:
        row = corrections.get(annotation['image_id'])
        if row is not None:
            assert annotation['category_id'] == row['predicted_category']
            assert annotation['bbox'] == row['sonar_box']
            annotation['category_id'] = row['reviewed_category']
            changed.add(annotation['image_id'])
    assert changed == corrections.keys()
    for image in data['images']:
        source = (original.parent / image['file_name']).resolve(strict=True)
        image['file_name'] = os.path.relpath(source, HERE).replace(os.sep, '/')
    data.pop('ledger_sha256')
    data.update(source_sha256=digest(original), category_review_sha256=digest(path),
                purpose='Category-only diagnostic on frozen members; uses existing box coordinates.')
    (HERE / 'category-only.coco.json').write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf8'
    )


def main():
    assert not CLIPPED.keys() & UNCERTAIN.keys()
    rows = list(get_rows())
    review_decisions = (2,) * 58 + (3,) * 26 + (1,)
    class_evidence = {
        1: 'RGB 可见宽卵形主体及侧面圆孔，与该录音的 100lbs_aircraft_bomb 一致',
        2: 'RGB 可见细长主体、缩窄尾杆及分叉尾翼，与该录音的 mortar_shell 一致',
        3: 'RGB 可见短粗筒状主体及开口、无分叉尾翼，与该录音的 incindiary_grenade 一致',
    }
    assert len(rows) == len(review_decisions)
    for index, (row, category) in enumerate(zip(rows, review_decisions, strict=True), start=1):
        assert category == row['camera_category'] != row['predicted_category']
        if index in CLIPPED:
            box_decision, reason = 'clipped', CLIPPED[index]
        elif index in UNCERTAIN:
            box_decision, reason = 'uncertain', UNCERTAIN[index]
        else:
            box_decision, reason = 'covers_main_echo', '伪框主体覆盖可辨识的主要连续回波，未见需要整框移动的明显偏移'
        row.update(reviewed_category=category, category_evidence=class_evidence[category],
                   box_decision=box_decision, box_evidence=reason)

    counts = Counter(row['box_decision'] for row in rows)
    result = dict(
        protocol_sha256=digest(PROTOCOL),
        parent_annotations_sha256=digest(RELEASE / 'train-core-and-pseudo.coco.json'),
        class_evidence='Agent 对配对 RGB 逐张作答，再与冻结相机类别和录音核对',
        box_evidence='Agent 对声呐局部原图及叠框逐张作答',
        reviewed=len(rows),
        recordings=len({row['recording'] for row in rows}),
        box_counts=dict(counts),
        rows=rows,
    )
    out = HERE / 'decisions.json'
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    save_category_only(rows, out)
    for row in rows:
        if row['box_decision'] == 'clipped':
            print(row['review_id'], row['sample'], row['box_evidence'])
    print(result['reviewed'], result['recordings'], result['box_counts'])


if __name__ == '__main__':
    main()
