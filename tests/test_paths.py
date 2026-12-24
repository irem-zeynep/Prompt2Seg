import unittest
from paths import annotation_path, image_path, image_directory


class DatasetPathTests(unittest.TestCase):
    def test_explicit_annotations_are_preserved(self):
        for dataset in ('COCO', 'DRAM', 'EHOS', 'CS', 'PIDRAY', 'ISHAPE', 'VOC2012', 'LVIS', 'HRSOD', 'WASTE'):
            with self.subTest(dataset=dataset):
                self.assertEqual(annotation_path(dataset, '/custom/annotations.json', '/other'), '/custom/annotations.json')

    def test_explicit_image_directory_takes_precedence(self):
        for dataset in ('COCO', 'PIDRAY', 'LVIS'):
            with self.subTest(dataset=dataset):
                self.assertEqual(image_path(dataset, 'nested/img.jpg', '/images', '/other'), '/images/nested/img.jpg')

    def test_default_paths_and_lvis_split(self):
        self.assertEqual(annotation_path('COCO'), 'data/coco/annotations/instances_val2017.json')
        self.assertEqual(image_directory('COCO', root='/coco'), '/coco/val2017')
        self.assertEqual(image_path('LVIS', 'train2017/img.jpg', root='/lvis'), '/lvis/train2017/img.jpg')

    def test_dram_legacy_annotation_paths_rebase(self):
        for filename in ('labels/scene/img.png', 'test/scene/img.png', '/old/labels/scene/img.png'):
            with self.subTest(filename=filename):
                self.assertEqual(image_path('DRAM', filename, root='/dram'), '/dram/test/scene/img.png')
        self.assertEqual(image_path('DRAM', 'labels/img.png', '/custom/images'), '/custom/images/img.png')

    def test_absolute_image_paths_are_preserved(self):
        self.assertEqual(image_path('COCO', '/existing/img.jpg', '/images'), '/existing/img.jpg')


if __name__ == '__main__':
    unittest.main()
