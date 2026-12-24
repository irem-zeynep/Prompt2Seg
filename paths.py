"""Portable dataset paths for the evaluation entry point."""
from pathlib import Path


ANNOTATIONS = {
    'COCO': 'annotations/instances_val2017.json',
    'DRAM': 'ann.json',
    'EHOS': 'test_ann-instances.json',
    'CS': 'test-ann-instances.json',
    'PIDRAY': 'annotations/test_easy.json',
    'ISHAPE': 'ann-instances.json',
    'VOC2012': 'ann-instances.json',
    'LVIS': 'ann.json',
    'HRSOD': 'ann-instances.json',
    'WASTE': 'ann-instances.json',
}


def dataset_directory(dataset, root=None):
    return Path(root) if root is not None else Path('data') / dataset.lower()


def annotation_path(dataset, explicit=None, root=None):
    if explicit is not None:
        return explicit
    return str(dataset_directory(dataset, root) / ANNOTATIONS[dataset])


def image_directory(dataset, explicit=None, root=None):
    if explicit is not None:
        return explicit
    directory = dataset_directory(dataset, root)
    suffix = {'COCO': 'val2017', 'PIDRAY': 'test', 'DRAM': 'test'}.get(dataset)
    return str(directory / suffix) if suffix else str(directory)


def image_path(dataset, filename, explicit=None, root=None):
    filename = filename.replace('\\', '/')
    if dataset == 'DRAM':
        for marker in ('/labels/', '/test/'):
            if marker in filename:
                filename = filename.split(marker, 1)[1]
                break
        filename = filename.lstrip('/')
        for prefix in ('labels/', 'test/'):
            if filename.startswith(prefix):
                filename = filename[len(prefix):]
                break
    elif dataset == 'CS':
        filename = filename.replace('_gtFine_instanceIds.jpg', '_leftImg8bit.png').replace('gtFine', 'leftImg8bit')
    elif dataset == 'VOC2012':
        filename = filename.replace('SegmentationObject', 'JPEGImages')
    elif dataset == 'WASTE':
        filename = filename.replace('sem_seg', 'data').replace('jpg', 'PNG')
    elif dataset not in {'COCO', 'PIDRAY', 'LVIS'}:
        filename = (filename.replace('instance_map', 'image').replace('masks', 'images')
                    .replace('labels', 'test').replace('label', 'image')
                    .replace('png', 'jpg').replace('HRSOD_test_mask', 'HRSOD_test'))
    # Valid absolute annotation filenames retain their meaning.
    return str(Path(image_directory(dataset, explicit, root)) / filename)
