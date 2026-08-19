import { ComponentFixture, TestBed } from '@angular/core/testing';

import { ModelAssetsUnavailableError } from '../core/model-contract';
import { InferenceService } from '../services/inference.service';
import { OpenCvService } from '../services/open-cv.service';
import { PipelineService } from '../services/pipeline.service';
import { HomePage } from './home.page';

describe('HomePage', () => {
  let component: HomePage;
  let fixture: ComponentFixture<HomePage>;

  beforeEach(async () => {
    const openCv = jasmine.createSpyObj<OpenCvService>('OpenCvService', ['load']);
    openCv.load.and.resolveTo({} as never);
    const inference = jasmine.createSpyObj<InferenceService>(
      'InferenceService',
      ['initialize'],
    );
    inference.initialize.and.rejectWith(
      new ModelAssetsUnavailableError('Modelos pendientes'),
    );
    const pipeline = jasmine.createSpyObj<PipelineService>(
      'PipelineService',
      ['analyze'],
      { busy: false },
    );

    await TestBed.configureTestingModule({
      imports: [HomePage],
      providers: [
        { provide: OpenCvService, useValue: openCv },
        { provide: InferenceService, useValue: inference },
        { provide: PipelineService, useValue: pipeline },
      ],
    }).compileComponents();
    fixture = TestBed.createComponent(HomePage);
    component = fixture.componentInstance;
    fixture.detectChanges();
    await fixture.whenStable();
  });

  it('se crea y explica que faltan modelos sin romper la pantalla', () => {
    expect(component).toBeTruthy();
    expect(component.engineState).toBe('models-missing');
    expect(component.statusMessage).toBe('Modelos pendientes');
  });
});
