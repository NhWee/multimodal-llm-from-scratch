import {buildScene} from './scene.mjs';

export function mainSlideCount(slides){
 const firstBackup=slides.findIndex(slide=>slide.backup);
 return firstBackup<0?slides.length:firstBackup;
}

export function buildEmbeddingScene(root,slides,presentation){
 return buildScene(root,slides,presentation,mainSlideCount(slides));
}
